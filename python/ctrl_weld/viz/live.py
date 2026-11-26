"""Helpers for the live twin node (no ROS imports): topics, throttling, timing.

The ROS node ``ctrl_weld_viz/twin_node`` is a thin layer: it converts messages
with :mod:`ctrl_weld.viz.ros_convert` and logs them with
:mod:`ctrl_weld.viz.scene`. What is left over and worth testing lives here.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ctrl_weld.config import CONFIG_ROOT

TOPICS_FILE = CONFIG_ROOT / "topics.yaml"


def load_topics(path: str | Path = TOPICS_FILE) -> dict[str, dict[str, str]]:
    """``configs/topics.yaml`` as ``{group: {key: name}}``."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a mapping of topic groups")
    return {
        str(g): {str(k): str(v) for k, v in (d or {}).items()} for g, d in data.items()
    }


def topic(topics: Mapping[str, Mapping[str, str]], key: str, default: str) -> str:
    """Look up ``"group.key"`` in ``topics``; ``default`` if it is not listed."""
    group, _, name = key.partition(".")
    return topics.get(group, {}).get(name, default)


class RateLimiter:
    """Pass at most ``hz`` events per second of *message* time.

    ``ready(t)`` is True for the first event, then whenever ``t`` is at least
    ``1 / hz`` after the last accepted event. A jump back in time (sim reset,
    bag loop) re-arms it. ``hz <= 0`` passes everything.
    """

    def __init__(self, hz: float) -> None:
        self.period = 1.0 / hz if hz > 0 else 0.0
        self.last: float | None = None

    def ready(self, t: float) -> bool:
        if self.last is not None and self.last <= t < self.last + self.period:
            return False
        self.last = t
        return True


@dataclass
class _Stat:
    count: int = 0
    cpu_s: float = 0.0
    wall_s: float = 0.0
    max_wall_s: float = 0.0


class CallbackStats:
    """CPU and wall time per callback type (thread-safe).

    ``with stats.measure("depth"): ...`` adds one sample. CPU time is the
    calling thread's (``time.thread_time``), so it is right under a
    multi-threaded executor too.
    """

    def __init__(self) -> None:
        self._stats: dict[str, _Stat] = {}
        self._lock = threading.Lock()

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        cpu0, wall0 = time.thread_time(), time.perf_counter()
        try:
            yield
        finally:
            cpu, wall = time.thread_time() - cpu0, time.perf_counter() - wall0
            with self._lock:
                s = self._stats.setdefault(name, _Stat())
                s.count += 1
                s.cpu_s += cpu
                s.wall_s += wall
                s.max_wall_s = max(s.max_wall_s, wall)

    def snapshot(self) -> dict[str, dict[str, float]]:
        """``{name: {count, cpu_ms_mean, wall_ms_mean, wall_ms_max}}``."""
        with self._lock:
            return {
                name: {
                    "count": s.count,
                    "cpu_ms_mean": 1e3 * s.cpu_s / s.count if s.count else 0.0,
                    "wall_ms_mean": 1e3 * s.wall_s / s.count if s.count else 0.0,
                    "wall_ms_max": 1e3 * s.max_wall_s,
                }
                for name, s in sorted(self._stats.items())
            }

    def summary(self) -> str:
        """One line per callback type, for the node's debug log."""
        rows = [
            f"{name}: n={int(v['count'])} cpu={v['cpu_ms_mean']:.2f} ms "
            f"wall={v['wall_ms_mean']:.2f} ms (max {v['wall_ms_max']:.1f} ms)"
            for name, v in self.snapshot().items()
        ]
        return "; ".join(rows) if rows else "no callbacks yet"

    def wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        """``fn`` measured under ``name`` (for subscription callbacks)."""

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with self.measure(name):
                return fn(*args, **kwargs)

        return wrapped
