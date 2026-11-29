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
    "cage": "st1000",  # configs/cage/<name>: the model (same as the localize node)
    "crossings": "weld",  # weld | top | all (same as the localize node)
    "job_file": "",  # same file as the localize node's job_file ("" = no job file); its `cage` wins over `cage`
    "model_dir": "/ws/data/models",  # uploaded IFC files are saved here
    "rerun_web_port": 9090,  # twin web viewer (HTTP)
    "rerun_ws_port": 9877,  # twin log stream (WebSocket)
    "localize_node": "localize",  # node name in /rosout
    "topics_file": "",
}


class UiNode(Node):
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
        self._set_model(str(job.get("cage") or p["cage"]))
        self._lines: deque[str] = deque(maxlen=2000)
        self._activity = ""
        self._report: dict[str, Any] | None = None
        self._last: dict[str, Any] | None = None
        self._busy = False
        cb = ReentrantCallbackGroup()
        self.cli_localize = self.create_client(
            Trigger, pipe["localize"], callback_group=cb
        )
        self.cli_abort = self.create_client(
            Trigger, pipe["localize_abort"], callback_group=cb
        )
        self.create_subscription(
            String, pipe["localize_report"], self._on_report, LATCHED, callback_group=cb
        )
        self.create_subscription(Log, "/rosout", self._on_log, 200, callback_group=cb)
        self.server = UiServer(
            self.state,
            {"localize": self.localize, "stop": self.stop},
            port=int(p["port"]),
            getters={"model": lambda: self._view},
            uploads={"ifc": self.upload_ifc},
        ).start()
        self.get_logger().info(
            f"operator UI: http://localhost:{self.server.port}/ "
            f"({len(self.ids)} crossings, job file {p['job_file'] or 'none'})"
        )

    # ------------------------------------------------------------ model

    def _set_model(self, cage_ref: str, model: Any = None) -> None:
        """Planned crossings and labels of a cage (config name or .ifc path)."""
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
            self.ids = list(ids)
            self.labels = {k: g.label for k, g in grid.items()}
            self._view = model_view(model, Path(cage_ref).name)

    def upload_ifc(self, body: bytes, filename: str) -> dict[str, Any]:
        """Save an uploaded IFC, read it and make it the cage of the job file."""
        job_path = str(self.p["job_file"])
        if not job_path:
            return {"ok": False, "message": "start the UI with -p job_file:=..."}
        if self._busy:
            return {"ok": False, "message": "a round is running"}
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
                "message": f"job file {job_path} has {len(job['done'])} welded "
                f"crossings for {Path(str(job.get('cage'))).name}: use a new job file",
            }
        job = {
            "cage": str(dst),
            "ifc_sha256": sha,
            "ifc_name": Path(filename).name,
            "done": job.get("done", []) if same else [],
            "visits": job.get("visits", []) if same else [],
        }
        tmp = Path(job_path + ".tmp")
        Path(job_path).parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(job, indent=1))
        tmp.replace(job_path)
        self._set_model(str(dst), model)
        with self._lock:
            self._report, self._last = None, None
            self._lines.clear()
        self.get_logger().info(f"IFC {filename} -> {dst}: {summary}")
        return {
            "ok": True,
            "message": f"{Path(filename).name} loaded",
            "summary": summary,
        }

    # ------------------------------------------------------------ inputs

    def _on_report(self, msg: String) -> None:
        try:
            rep = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        g = rep.get("global", {})
        with self._lock:
            self._report = rep
            self._last = {
                "status": g.get("status", "?"),
                "score": g.get("score"),
                "margin": g.get("margin"),
                "message": g.get("reason", ""),
            }

    def _on_log(self, msg: Log) -> None:
        if msg.name != self.p["localize_node"]:
            return
        with self._lock:
            self._lines.append(msg.msg)
            self._activity = msg.msg

    def _job(self) -> dict[str, Any] | None:
        path = str(self.p["job_file"])
        if not path or not Path(path).exists():
            return None
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            return None

    # ------------------------------------------------------------ API

    def state(self) -> dict[str, Any]:
        with self._lock:
            table = CrossingTable(self.ids, self.labels)
            view = self._view
            report, lines = self._report, list(self._lines)
            last, activity, busy = self._last, self._activity, self._busy
        # Order: job (all rounds), last report, then the live lines of this round.
        table.apply_job(self._job())
        table.apply_report(report)
        table.apply_lines(lines)
        return {
            "connected": self.cli_localize.service_is_ready(),
            "busy": busy,
            "activity": activity,
            "last": last,
            "model": {"source": view["source"], **view["summary"]},
            "counts": table.counts(),
            "rows": table.rows(),
            "rerun": {
                "web_port": int(self.p["rerun_web_port"]),
                "ws_port": int(self.p["rerun_ws_port"]),
            },
        }

    def localize(self) -> dict[str, Any]:
        with self._lock:
            if self._busy:
                return {"ok": False, "message": "a round is already running"}
            if not self.cli_localize.service_is_ready():
                return {"ok": False, "message": "localize node not running"}
            self._busy = True
            self._lines.clear()  # live lines of this round only
        fut = self.cli_localize.call_async(Trigger.Request())
        fut.add_done_callback(self._on_done)
        return {"ok": True, "message": "round started"}

    def _on_done(self, fut: Any) -> None:
        res = fut.result()
        with self._lock:
            self._busy = False
            if res is not None and not res.success:
                # failures before a report (e.g. aborted, no IK) come as text
                msg = res.message
                if not msg.startswith("{"):
                    self._last = {"status": "FAILED", "message": msg}

    def stop(self) -> dict[str, Any]:
        if not self.cli_abort.service_is_ready():
            return {"ok": False, "message": "localize node not running"}
        self.cli_abort.call_async(Trigger.Request())
        return {"ok": True, "message": "stop requested"}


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
