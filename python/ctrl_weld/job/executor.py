"""Job executor: the worker workflow state machine and the per-crossing loop.

Pure Python, no ROS. The robot side is a :class:`Cell` (``FakeCell`` for
tests and ``make ui-fake``; ``ctrl_weld_job``'s ROS cell for the sim). The
executor is the **only writer** of the job file (``docs/web_ui.md`` §3): the
UI sends commands, the executor applies them in its own thread, saves the job
and calls ``on_change`` with a snapshot.

States (``docs/web_ui.md`` §6)::

    no_job --load--> planned --localize--> localizing --> checking_reach --> ready --start--> welding
    welding --pause/stop--> paused --start--> welding
    welding --nothing reachable, planned left--> move_robot --localize--> localizing
    welding --no planned left--> done ;  any --robot error--> error

``checking_reach`` (after every successful localize): IK for every planned
crossing, nearest first from the TCP and each seeded by the previous
solution, as the run does. Crossings that fail are ``out_of_reach`` from this
robot position before Start, so the UI can show them; Stop ends the check
early (the rest stay unchecked and are tried in the run).

Per crossing (in ``welding``)::

    refine  -> None: skip not_found ;  gap > limit: skip gap
    plan    -> None: out of reach from here (stays planned, see move_robot)
    execute -> contact / failed: skip unreachable ; cancelled: back to paused
            -> ok: welded

Crossings out of reach from this robot position are **not** skipped: they stay
planned, and when nothing reachable is left the executor goes to
``move_robot``. "Hand over" then gives them to the workers (skip unreachable).
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.model import Cage
from ctrl_weld.job.job import Job, JobStateError, Reason, Status


class State(str, Enum):
    NO_JOB = "no_job"
    PLANNED = "planned"
    LOCALIZING = "localizing"
    CHECKING = "checking_reach"
    READY = "ready"
    WELDING = "welding"
    PAUSED = "paused"
    MOVE_ROBOT = "move_robot"
    DONE = "done"
    ERROR = "error"


# Commands allowed per state (anything else is rejected -> HTTP 409).
# mark_all_tied: every tie_hand crossing at once (the workers tied them all).
ALLOWED: dict[State, set[str]] = {
    State.NO_JOB: {"load"},
    State.PLANNED: {"load", "localize", "mark_tied", "mark_all_tied"},
    State.LOCALIZING: {"stop"},
    State.CHECKING: {"stop", "mark_tied", "mark_all_tied"},
    State.READY: {"load", "localize", "start", "mark_tied", "mark_all_tied"},
    State.WELDING: {"pause", "stop", "mark_tied", "mark_all_tied"},
    State.PAUSED: {"start", "stop", "localize", "mark_tied", "mark_all_tied", "load"},
    State.MOVE_ROBOT: {"localize", "mark_tied", "mark_all_tied", "load", "hand_over"},
    State.DONE: {"load", "mark_tied", "mark_all_tied", "localize"},
    State.ERROR: {"load", "localize", "stop"},
}


class CommandRejected(RuntimeError):
    """A command the current state does not allow (or bad arguments)."""


# ---------------------------------------------------------------- robot side
@dataclass
class Target:
    """A crossing to weld, in the world frame (model point moved by the pose)."""

    id: int
    point: NDArray[np.float64]
    normal: NDArray[np.float64]
    dir_a: NDArray[np.float64]
    dir_b: NDArray[np.float64]
    radius: float  # [m] of the upper bar


@dataclass
class Refined:
    point: NDArray[np.float64]
    gap: float | None = None  # [m] bar surface gap, None = not measured


@dataclass
class ExecResult:
    ok: bool
    cancelled: bool = False
    contact: bool = False
    message: str = ""


class Cell(Protocol):
    """What the executor needs from the robot, camera and localization."""

    def localize(self) -> NDArray[np.float64]: ...  # T_world_cage, raises on failure
    def refine(self, t: Target) -> Refined | None: ...  # None: no crossing found
    def plan(
        self, t: Target, point: NDArray[np.float64]
    ) -> Any | None: ...  # None: out of reach
    def check_reach(
        self, t: Target, seed: Any | None
    ) -> tuple[
        bool, Any | None
    ]: ...  # (reachable, seed for the next check); seed None = now
    def execute(
        self, plan: Any, dwell: float
    ) -> ExecResult: ...  # approach, dwell, retract
    def recover(self) -> ExecResult: ...  # back off after a contact / failure
    def cancel(self) -> None: ...  # stop the current motion (any thread)
    def tcp_position(self) -> NDArray[np.float64]: ...  # [m] world, for ordering


# ---------------------------------------------------------------- snapshot
@dataclass
class Snapshot:
    state: State
    action: str  # what is happening now (i18n key + crossing id)
    job: dict[str, Any] | None  # Job.to_dict() + report, or None
    message: str = ""  # last error / info (shown in the UI)
    out_of_reach: list[int] = field(default_factory=list)
    current: int | None = None  # crossing being worked on
    T_world_cage: list[list[float]] | None = None
    reach: dict[str, Any] = field(default_factory=dict)  # checked, total, done

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "action": self.action,
            "message": self.message,
            "out_of_reach": self.out_of_reach,
            "current": self.current,
            "T_world_cage": self.T_world_cage,
            "reach": self.reach,
            "job": self.job,
        }


class Executor:
    """Runs the job in a worker thread; commands are queued from any thread."""

    def __init__(
        self,
        cell: Cell,
        *,
        on_change: Callable[[Snapshot], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cell = cell
        self.on_change = on_change or (lambda s: None)
        self.clock = clock
        self.job: Job | None = None
        self.cage: Cage | None = None
        self.path: Path | None = None
        self.state = State.NO_JOB
        self.action = "idle"
        self.message = ""
        self.current: int | None = None
        self.region: set[int] | None = None
        self.out_of_reach: set[int] = set()
        self.reach: dict[str, Any] = {}  # progress of the last reach check
        self._lock = threading.RLock()
        self._q: queue.Queue[tuple[str, dict]] = queue.Queue()
        self._pause = threading.Event()
        self._thread: threading.Thread | None = None
        self._alive = False

    # ------------------------------------------------------------ public API
    def submit(self, cmd: str, **kw: Any) -> None:
        """Queue a command, or raise :class:`CommandRejected` if not allowed now."""
        with self._lock:
            if cmd not in ALLOWED[self.state]:
                raise CommandRejected(
                    f"{cmd!r} not allowed in state {self.state.value}"
                )
            if cmd in ("pause", "stop"):
                # Take effect now (the worker thread may be inside a crossing).
                self._pause.set()
                if cmd == "stop":
                    self.cell.cancel()
                return
            if cmd == "mark_tied":
                self._mark_tied([int(kw["crossing_id"])])
                return
            if cmd == "mark_all_tied":
                assert self.job is not None
                self._mark_tied(self.job.in_status(Status.TIE_HAND))
                return
            if cmd in ("start", "localize"):
                self._pause.clear()
        self._q.put((cmd, kw))

    def snapshot(self) -> Snapshot:
        with self._lock:
            job = None
            if self.job is not None:
                job = self.job.to_dict()
                job["report"] = self.job.report()
            return Snapshot(
                self.state,
                self.action,
                job,
                self.message,
                sorted(self.out_of_reach),
                self.current,
                self.job.T_world_cage if self.job else None,
                dict(self.reach),
            )

    def start_thread(self) -> None:
        self._alive = True
        self._thread = threading.Thread(target=self._run, name="executor", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._alive = False
        self._pause.set()
        self._q.put(("_quit", {}))
        if self._thread:
            self._thread.join(timeout=5)

    def run_pending(self) -> None:
        """Process queued commands in the calling thread (tests, no worker thread)."""
        while True:
            try:
                cmd, kw = self._q.get_nowait()
            except queue.Empty:
                return
            self._handle(cmd, kw)

    # ------------------------------------------------------------ internals
    def _run(self) -> None:
        while self._alive:
            cmd, kw = self._q.get()
            if cmd == "_quit":
                return
            self._handle(cmd, kw)

    def _set(self, state: State | None = None, action: str | None = None, message: str | None = None) -> None:  # fmt: skip
        with self._lock:
            if state is not None:
                self.state = state
            if action is not None:
                self.action = action
            if message is not None:
                self.message = message
        self.on_change(self.snapshot())

    def _save(self) -> None:
        if self.job is not None and self.path is not None:
            self.job.save(self.path)

    def _handle(self, cmd: str, kw: dict) -> None:
        try:
            getattr(self, f"_do_{cmd}")(**kw)
        except Exception as exc:  # noqa: BLE001 - shown in the UI, never fatal
            self._set(State.ERROR, "idle", f"{cmd}: {exc}")

    def _do_load(self, job: Job, cage: Cage, path: str | Path | None = None) -> None:
        job.check_cage(cage)
        with self._lock:
            self.job, self.cage = job, cage
            self.path = Path(path) if path else None
            self.out_of_reach.clear()
            self.reach = {}
            self.region = None
            self.current = None
        self._save()
        state = State.READY if job.T_world_cage is not None else State.PLANNED
        self._set(state, "idle", f"loaded {job.name}")

    def _do_localize(self) -> None:
        self._set(State.LOCALIZING, "localizing", "")
        T = self.cell.localize()
        with self._lock:
            assert self.job is not None
            self.job.set_pose(T, t=self.clock(), note="localize")
            self.out_of_reach.clear()
        self._save()
        self._check_reach()
        n = len(self.out_of_reach)
        msg = "localized" + (f", {n} out of reach from here" if n else "")
        self._set(State.READY if self._planned() else State.DONE, "idle", msg)

    def _check_reach(self) -> None:
        """Mark the planned crossings this robot position cannot reach (before Start)."""
        with self._lock:
            left = set(self._planned())
            self.out_of_reach.clear()
            self.reach = {"checked": 0, "total": len(left), "done": False}
        self._set(State.CHECKING, "checking_reach", "")
        pos, seed = self.cell.tcp_position(), None
        while left:
            if self._pause.is_set():  # Stop: the rest stay unchecked
                return
            t = self._nearest(sorted(left), pos)
            left.discard(t.id)
            ok, new_seed = self.cell.check_reach(t, seed)
            with self._lock:
                if ok:
                    pos, seed = t.point, new_seed
                else:
                    self.out_of_reach.add(t.id)
                self.reach["checked"] += 1
            self.on_change(self.snapshot())
        with self._lock:
            self.reach["done"] = True
            self.reach["far"] = len(self.out_of_reach)  # kept after a hand over

    def _do_hand_over(self) -> None:
        with self._lock:
            assert self.job is not None
            for cid in sorted(self.out_of_reach):
                if self.job.crossings[cid].status is Status.PLANNED:
                    self.job.mark_skipped(
                        cid, Reason.UNREACHABLE, t=self.clock(), note="out of reach"
                    )
            self.out_of_reach.clear()
        self._save()
        self._set(
            State.DONE if not self._planned() else State.READY, "idle", "handed over"
        )

    def _do_start(self, region: list[int] | None = None) -> None:
        with self._lock:
            if region is not None:
                self.region = {int(c) for c in region}
        self._set(State.WELDING, "welding", "")
        while True:
            if self._pause.is_set():
                self._set(State.PAUSED, "idle", "")
                return
            target = self._next_target()
            if target is None:
                planned = self._planned()  # within the region, if any
                left = [c for c in planned if c not in self.out_of_reach]
                far = [c for c in planned if c in self.out_of_reach]
                if far and not left:
                    self._set(State.MOVE_ROBOT, "idle", f"{len(far)} out of reach")
                else:
                    self._set(State.DONE, "idle", "")
                return
            if not self._weld_one(target):
                return

    def _weld_one(self, t: Target) -> bool:
        """One crossing. Returns False when the loop must stop (paused/error)."""
        with self._lock:
            self.current = t.id
        self._set(action="look")
        ref = self.cell.refine(t)
        assert self.job is not None
        limit = float(self.job.params.get("gap_limit", 0.002))
        if ref is None:
            return self._skip(t.id, Reason.NOT_FOUND, "")
        if ref.gap is not None and ref.gap > limit:
            return self._skip(t.id, Reason.GAP, f"{ref.gap * 1e3:.1f} mm")
        self._set(action="plan")
        plan = self.cell.plan(t, ref.point)
        if plan is None:
            with self._lock:
                self.out_of_reach.add(t.id)
                self.current = None
            self._set(action="idle")
            return True
        self._set(action="weld")
        res = self.cell.execute(plan, float(self.job.params.get("dwell", 1.0)))
        if res.ok:
            with self._lock:
                if (
                    self.job.crossings[t.id].status is Status.PLANNED
                ):  # not tied meanwhile
                    self.job.mark_welded(t.id, t=self.clock())
                self.current = None
            self._save()
            self._set(action="idle")
            return True
        if res.cancelled:
            with self._lock:
                self.current = None
            self._set(State.PAUSED, "idle", "stopped")
            return False
        note = "contact" if res.contact else res.message
        self._skip(t.id, Reason.UNREACHABLE, note)
        back = self.cell.recover()
        if not back.ok:
            self._set(State.ERROR, "idle", f"recover failed: {back.message}")
            return False
        return True

    def _skip(self, cid: int, reason: Reason, note: str) -> bool:
        with self._lock:
            assert self.job is not None
            if self.job.crossings[cid].status is Status.PLANNED:
                self.job.mark_skipped(cid, reason, t=self.clock(), note=note or None)
            self.current = None
        self._save()
        self._set(action="idle")
        return True

    def _mark_tied(self, cids: list[int]) -> None:
        """Mark crossings tied: one save and one view update for the whole list."""
        assert self.job is not None
        try:
            for cid in cids:
                self.job.mark_tied(cid, t=self.clock())
                self.out_of_reach.discard(cid)
        except (JobStateError, KeyError) as exc:
            raise CommandRejected(str(exc)) from exc
        finally:
            self._save()
        if self.state is State.MOVE_ROBOT and not self.out_of_reach:
            self.state = State.READY if self._planned() else State.DONE
        self.on_change(self.snapshot())

    def _planned(self) -> list[int]:
        assert self.job is not None
        ids = self.job.in_status(Status.PLANNED)
        return [c for c in ids if self.region is None or c in self.region]

    def _next_target(self) -> Target | None:
        """Nearest planned, not-yet-out-of-reach crossing to the TCP."""
        with self._lock:
            assert self.job is not None and self.cage is not None
            ids = [c for c in self._planned() if c not in self.out_of_reach]
            if not ids or self.job.T_world_cage is None:
                return None
            return self._nearest(ids, self.cell.tcp_position())

    def _nearest(self, ids: list[int], pos: NDArray[np.float64]) -> Target:
        """The crossing of ``ids`` nearest to ``pos`` (world), as a Target."""
        with self._lock:
            assert self.job is not None and self.cage is not None
            assert self.job.T_world_cage is not None
            T = np.asarray(self.job.T_world_cage)
            R, p = T[:3, :3], T[:3, 3]
            by_id = {c.id: c for c in self.cage.crossings}
            pts = np.array([R @ by_id[c].point + p for c in ids])
            k = int(np.argmin(np.linalg.norm(pts - pos, axis=1)))
            c = by_id[ids[k]]
            ra, rb = (self.cage.bar(b).radius for b in c.bar_ids)
            return Target(
                c.id, pts[k], R @ c.normal, R @ c.dir_a, R @ c.dir_b, max(ra, rb)
            )


# ---------------------------------------------------------------- fake cell
class FakeCell:
    """Robot-free cell: fixed pose, timed moves, reach limited to a radius.

    ``reach``: crossings farther than this from ``base`` [m] are out of reach.
    ``contact_every``: every n-th executed crossing reports a contact (0 = never).
    """

    def __init__(
        self,
        T_world_cage: NDArray[np.float64],
        *,
        reach: float = 1e9,
        base: NDArray[np.float64] | None = None,
        move_time: float = 0.0,
        contact_every: int = 0,
        localize_time: float = 0.0,
        check_time: float = 0.0,
    ) -> None:
        self.T = np.asarray(T_world_cage, float)
        self.reach = reach
        self.base = np.zeros(3) if base is None else np.asarray(base, float)
        self.move_time = move_time
        self.localize_time = localize_time
        self.check_time = check_time  # [s] per crossing in check_reach
        self.contact_every = contact_every
        self._n = 0
        self._tcp = self.base + [0.5, 0.0, 0.5]
        self._cancel = threading.Event()

    def localize(self) -> NDArray[np.float64]:
        time.sleep(self.localize_time)
        return self.T.copy()

    def refine(self, t: Target) -> Refined | None:
        return Refined(t.point.copy(), None)

    def plan(self, t: Target, point: NDArray[np.float64]) -> Any | None:
        return point if np.linalg.norm(point - self.base) <= self.reach else None

    def check_reach(self, t: Target, seed: Any | None) -> tuple[bool, Any | None]:
        time.sleep(self.check_time)
        return bool(np.linalg.norm(t.point - self.base) <= self.reach), seed

    def execute(self, plan: Any, dwell: float) -> ExecResult:
        self._cancel.clear()
        if self._cancel.wait(self.move_time):
            return ExecResult(False, cancelled=True)
        self._n += 1
        self._tcp = np.asarray(plan, float)
        if self.contact_every and self._n % self.contact_every == 0:
            return ExecResult(False, contact=True, message="contact")
        return ExecResult(True)

    def recover(self) -> ExecResult:
        return ExecResult(True)

    def cancel(self) -> None:
        self._cancel.set()

    def tcp_position(self) -> NDArray[np.float64]:
        return self._tcp.copy()


__all__ = [
    "ALLOWED",
    "Cell",
    "CommandRejected",
    "ExecResult",
    "Executor",
    "FakeCell",
    "Refined",
    "Snapshot",
    "State",
    "Target",
]
