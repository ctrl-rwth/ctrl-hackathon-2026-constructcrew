"""Operator web UI node: 3D twin, Localize / Stop, crossing list.

Serves ``ctrl_weld.ui`` on ``http://<host>:<port>/`` (default 8090). The page
embeds the Rerun web viewer of the twin (ports ``rerun_web_port`` /
``rerun_ws_port``), calls the localize node's services (``localize``,
``localize_abort`` in ``configs/topics.yaml``) and lists the planned weld
crossings with their state from the job file, the round report and the live
visit lines of the localize node log (``/rosout``). No robot motion here: the
localize node does all of it.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import deque
from pathlib import Path
from typing import Any

import rclpy
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.grid import grid_indices, weld_split
from ctrl_weld.cage.ifc import cage_from_ifc
from ctrl_weld.ui.model import model_view
from ctrl_weld.ui.server import UiServer
from ctrl_weld.ui.state import CrossingTable
from rcl_interfaces.msg import Log
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

LATCHED = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)

PARAMS: dict[str, Any] = {
    "port": 8090,  # HTTP port of the UI
    "crossings": "weld",  # weld | top | all (same as the localize node)
    "job_file": "",  # same file as the localize node's job_file ("" = no job file); its `cage` wins over `cage`
    "model_dir": "/ws/data/models",  # uploaded IFC files are saved here
    "rerun_web_port": 9090,  # twin web viewer (HTTP)
    "rerun_ws_port": 9877,  # twin log stream (WebSocket)
    "localize_node": "localize",  # node name in /rosout
    "topics_file": "",
}


class UiNode(Node):
    """Steps: 1 model (IFC upload; no geometry before it), 2 plan (reference
    crossing for the localization click, then the weld crossings; saved in the
    job file), 3 localize (scan only), 4 weld (visits)."""

    def __init__(self) -> None:
        super().__init__("ui")
        for k, v in PARAMS.items():
            self.declare_parameter(k, v)
        p = {k: self.get_parameter(k).value for k in PARAMS}
        self.p = p
        from ctrl_weld_sim.convert import load_topics

        pipe = load_topics(p["topics_file"] or None)["pipeline"]
        self._lock = threading.Lock()
        job = self._job() or {}
        self._view: dict[str, Any] | None = None
        self.cage_ref, self.default_ids, self.top_ids, self.labels = "", [], set(), {}
        if job.get("cage"):  # the model of an earlier upload
            self._set_model(str(job["cage"]))
        self._lines: deque[str] = deque(maxlen=2000)
        self._activity = ""
        self._report: dict[str, Any] | None = None
        self._loc: dict[str, Any] | None = None  # last scan result (step 3)
        self._error = ""
        self._task: str | None = None  # "scan" | "weld" while running
        cb = ReentrantCallbackGroup()
        self.cli = {
            name: self.create_client(Trigger, pipe[key], callback_group=cb)
            for name, key in (
                ("scan", "localize_scan"),
                ("weld", "weld"),
                ("stop", "localize_abort"),
            )
        }
        self.create_subscription(
            String, pipe["localize_report"], self._on_report, LATCHED, callback_group=cb
        )
        self.create_subscription(Log, "/rosout", self._on_log, 200, callback_group=cb)
        self.server = UiServer(
            self.state,
            {
                "scan": lambda: self._start("scan"),
                "weld": lambda: self._start("weld"),
                "stop": self.stop,
            },
            port=int(p["port"]),
            getters={"model": lambda: self._view, "plan": self.plan},
            uploads={"ifc": self.upload_ifc, "plan": self.save_plan},
        ).start()
        self.get_logger().info(
            f"operator UI: http://localhost:{self.server.port}/ "
            f"(job file {p['job_file'] or 'none'})"
        )

    # ------------------------------------------------------------ job file

    def _job(self) -> dict[str, Any] | None:
        path = str(self.p["job_file"])
        if not path or not Path(path).exists():
            return None
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def _job_rev(self) -> float:
        """Modification time of the job file (the page reloads the plan on change)."""
        try:
            return Path(str(self.p["job_file"])).stat().st_mtime
        except OSError:
            return 0.0

    def _write_job(self, job: dict[str, Any]) -> None:
        path = Path(str(self.p["job_file"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(job, indent=1))
        tmp.replace(path)

    def _check_idle(self) -> str:
        if not str(self.p["job_file"]):
            return "start the UI with -p job_file:=..."
        if self._task:
            return f"{self._task} is running"
        return ""

    # ------------------------------------------------------------ step 1: model

    def _set_model(self, cage_ref: str, model: Any = None) -> None:
        """Default plan and labels of a cage (config name or .ifc path)."""
        model = model if model is not None else generate_from_config(cage_ref, 0)
        grid = grid_indices(model)
        which = str(self.p["crossings"])
        if which == "weld":
            ids = weld_split(model, layer="top").weld
        elif which == "top":
            ids = [i for i, g in grid.items() if g.layer == "top"]
        else:
            ids = [c.id for c in model.crossings]
        with self._lock:
            self.cage_ref = cage_ref
            self.default_ids = list(ids)
            self.top_ids = {i for i, g in grid.items() if g.layer == "top"}
            self.labels = {k: g.label for k, g in grid.items()}
            self._view = model_view(model, Path(cage_ref).name)

    def upload_ifc(self, body: bytes, filename: str) -> dict[str, Any]:
        """Save an uploaded IFC, read it and make it the cage of the job file."""
        if err := self._check_idle():
            return {"ok": False, "message": err}
        name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
        if not name.lower().endswith(".ifc"):
            return {"ok": False, "message": f"{filename}: not an .ifc file"}
        out = Path(self.p["model_dir"])
        out.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256(body).hexdigest()
        dst = out / f"{Path(name).stem}_{sha[:8]}.ifc"
        dst.write_bytes(body)
        try:
            model, summary = cage_from_ifc(dst)
        except Exception as exc:  # noqa: BLE001 - shown in the page
            dst.unlink(missing_ok=True)
            return {"ok": False, "message": f"{filename}: {exc}"}
        job = self._job() or {}
        same = job.get("cage") == str(dst)
        if job.get("done") and not same:
            return {
                "ok": False,
                "message": f"job file {self.p['job_file']} has {len(job['done'])} "
                f"welded crossings for {Path(str(job.get('cage'))).name}: "
                "use a new job file",
            }
        keep = ("done", "visits", "plan", "reference_id") if same else ()
        new = {
            "cage": str(dst),
            "ifc_sha256": sha,
            "ifc_name": Path(filename).name,
            "done": [],
            "visits": [],
        }
        self._write_job(new | {k: job[k] for k in keep if k in job})
        self._set_model(str(dst), model)
        with self._lock:
            self._report, self._loc = None, None
            self._lines.clear()
        self.get_logger().info(f"IFC {filename} -> {dst}: {summary}")
        return {"ok": True, "message": f"{filename} loaded", "summary": summary}

    # ------------------------------------------------------------ step 2: plan

    def plan(self) -> dict[str, Any]:
        job = self._job() or {}
        return {
            "plan": job.get("plan") or self.default_ids,
            "default": self.default_ids,
            "reference_id": job.get("reference_id"),
            "saved": bool(job.get("plan")),
            "done": job.get("done", []),
        }

    def save_plan(self, body: bytes, _name: str) -> dict[str, Any]:
        """``{"reference_id": id, "plan": [ids]}`` into the job file."""
        if err := self._check_idle():
            return {"ok": False, "message": err}
        if self._view is None:
            return {"ok": False, "message": "upload the IFC file first (step 1)"}
        d = json.loads(body)
        rid = d.get("reference_id")
        if rid is None:
            return {"ok": False, "message": "pick the reference crossing first"}
        if int(rid) not in self.labels:
            return {"ok": False, "message": f"unknown reference crossing {rid}"}
        ids = [int(i) for i in d.get("plan", [])]
        bad = [i for i in ids if i not in self.top_ids]
        if bad or not ids:
            return {"ok": False, "message": f"no or unknown weld crossings: {bad[:5]}"}
        job = self._job() or {}
        job["plan"] = ids
        job["reference_id"] = int(rid)
        self._write_job(job)
        with self._lock:
            self._loc = None  # the plan changed: localize again
        return {"ok": True, "message": f"plan saved: {len(ids)} crossings"}

    # ------------------------------------------------------------ steps 3, 4

    def _start(self, task: str) -> dict[str, Any]:
        with self._lock:
            if self._task:
                return {"ok": False, "message": f"{self._task} is running"}
            if not self.cli[task].service_is_ready():
                return {"ok": False, "message": "localize node not running"}
            if self._view is None:
                return {"ok": False, "message": "upload the IFC file first (step 1)"}
            if not (self._job() or {}).get("plan"):
                return {"ok": False, "message": "save the plan first (step 2)"}
            if task == "weld" and not (self._loc and self._loc["status"] == "OK"):
                return {"ok": False, "message": "localize first (step 3)"}
            self._task, self._error = task, ""
            self._lines.clear()  # live lines of this run only
            if task == "scan":
                self._loc = None
        fut = self.cli[task].call_async(Trigger.Request())
        fut.add_done_callback(lambda f: self._on_done(task, f))
        return {"ok": True, "message": f"{task} started"}

    def _on_done(self, task: str, fut: Any) -> None:
        res = fut.result()
        with self._lock:
            self._task = None
            if res is None:
                self._error = f"{task}: no answer"
            elif not res.message.startswith("{"):
                self._error = f"{task}: {res.message}"  # failed before a report
            elif task == "scan":
                g = json.loads(res.message).get("global", {})
                self._loc = {
                    "status": g.get("status", "?"),
                    "score": g.get("score"),
                    "margin": g.get("margin"),
                    "message": g.get("reason", ""),
                }

    def stop(self) -> dict[str, Any]:
        if not self.cli["stop"].service_is_ready():
            return {"ok": False, "message": "localize node not running"}
        self.cli["stop"].call_async(Trigger.Request())
        return {"ok": True, "message": "stop requested"}

    # ------------------------------------------------------------ inputs

    def _on_report(self, msg: String) -> None:
        try:
            rep = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self._lock:
            self._report = rep

    def _on_log(self, msg: Log) -> None:
        if msg.name != self.p["localize_node"]:
            return
        with self._lock:
            self._lines.append(msg.msg)
            self._activity = msg.msg

    # ------------------------------------------------------------ state

    def state(self) -> dict[str, Any]:
        job = self._job() or {}
        with self._lock:
            ids = [int(i) for i in job.get("plan") or self.default_ids]
            table = CrossingTable(ids, self.labels)
            view, report, lines = self._view, self._report, list(self._lines)
            loc, task, error, activity = (
                self._loc,
                self._task,
                self._error,
                self._activity,
            )
        # Order: job (all rounds), last report, then the live lines of this run.
        table.apply_job(job)
        table.apply_report(report)
        table.apply_lines(lines)
        counts = table.counts()
        rid = job.get("reference_id")
        return {
            "connected": self.cli["scan"].service_is_ready(),
            "job_rev": self._job_rev(),
            "task": task,
            "busy": task is not None,
            "error": error,
            "activity": activity,
            "steps": {
                "model": view is not None,
                "plan": bool(job.get("plan")),
                "localize": (loc or {}).get("status", ""),
                "weld": counts["welded"] == len(ids) and len(ids) > 0,
            },
            "model": None
            if view is None
            else {"source": view["source"], **view["summary"]},
            "plan": {
                "count": len(ids),
                "reference": None
                if rid is None
                else self.labels.get(int(rid), str(rid)),
            },
            "localization": loc,
            "counts": counts,
            "rows": table.rows(),
            "rerun": {
                "web_port": int(self.p["rerun_web_port"]),
                "ws_port": int(self.p["rerun_ws_port"]),
            },
        }


def main() -> None:
    rclpy.init()
    node = UiNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.server.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
