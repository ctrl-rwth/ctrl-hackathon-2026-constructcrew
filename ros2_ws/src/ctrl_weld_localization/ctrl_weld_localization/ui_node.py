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

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

import rclpy
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.grid import grid_indices, weld_split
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
    "job_file": "",  # same file as the localize node's job_file ("" = no job file)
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
        model = generate_from_config(str(p["cage"]), 0)
        grid = grid_indices(model)
        which = str(p["crossings"])
        if which == "weld":
            ids = weld_split(model, layer="top").weld
        elif which == "top":
            ids = [i for i, g in grid.items() if g.layer == "top"]
        else:
            ids = [c.id for c in model.crossings]
        self.ids = list(ids)
        self.labels = {k: g.label for k, g in grid.items()}
        self._lock = threading.Lock()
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
        ).start()
        self.get_logger().info(
            f"operator UI: http://localhost:{self.server.port}/ "
            f"({len(self.ids)} crossings, job file {p['job_file'] or 'none'})"
        )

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
        table = CrossingTable(self.ids, self.labels)
        with self._lock:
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
