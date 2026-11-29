"""Localization smoke test client (``make loc-smoke``), sim only.

Calls ``pipeline.localize`` and compares the report with the sim ground
truth ``/sim/gt/cage`` (metrics only, AGENTS.md rule 3):

* global pose: cage-centre distance and rotation vs the ground-truth pose;
* OK crossings: |measured - ground truth| (false OK: > ``false_ok_mm``);
* hovers: |TCP at the dwell - ground-truth hover point| where the hover point
  is the ground-truth crossing + normal * (2 r + clearance).

Exit 0 = PASS: global OK, no false OK, every hover within ``hover_max_mm``.
Prints one JSON summary line (for RUNS.md).
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import rclpy
from ctrl_weld.geometry import transform_points, transform_vectors
from ctrl_weld.localization.global_pose import pose_distance
from ctrl_weld.viz.ros_convert import cage_from_json
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

PARAMS = {
    "timeout": 1800.0,  # s (wall) for the whole localization + visits
    "hover_clearance": 0.010,  # m, must match the node
    "false_ok_mm": 3.0,
    "hover_max_mm": 3.0,
    "topics_file": "",
}


class Smoke(Node):
    def __init__(self) -> None:
        super().__init__("loc_smoke")
        for k, v in PARAMS.items():
            self.declare_parameter(k, v)
        self.p = {k: self.get_parameter(k).value for k in PARAMS}
        from ctrl_weld_sim.convert import load_topics

        t = load_topics(self.p["topics_file"] or None)
        self.gt = None
        self._got = threading.Event()
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(String, t["sim_gt"]["cage"], self._on_gt, qos)
        self.cli = self.create_client(Trigger, t["pipeline"]["localize"])

    def _on_gt(self, msg: String) -> None:
        self.gt = cage_from_json(msg.data)
        self._got.set()


def evaluate(report: dict, gt, clearance: float, false_ok_mm: float) -> dict:
    g = report["global"]
    T = np.asarray(g["T_world_cage"])
    pts = np.vstack([b.points for b in gt.bars])
    center = np.r_[
        0.5 * (pts.min(0)[:2] + pts.max(0)[:2]), 0.5 * (pts.min(0)[2] + pts.max(0)[2])
    ]
    te, re = pose_distance(T, gt.T_world_cage, center)
    gtc = {c.id: c for c in gt.crossings}
    radius = {b.id: b.radius for b in gt.bars}
    errs, false_ok = [], []
    for c in report["crossings"]:
        if c["status"] != "OK":
            continue
        ref = gtc.get(c["id"])
        if ref is None:
            false_ok.append(c["id"])
            continue
        e = (
            float(
                np.linalg.norm(
                    np.asarray(c["point"])
                    - transform_points(gt.T_world_cage, ref.point)
                )
            )
            * 1e3
        )
        errs.append(e)
        if e > false_ok_mm:
            false_ok.append(c["id"])
    hov = []
    unreachable = 0
    for v in report["visits"]:
        if "tcp" not in v:
            unreachable += 1
            continue
        ref = gtc[v["id"]]
        n = transform_vectors(gt.T_world_cage, ref.normal)
        p = transform_points(gt.T_world_cage, ref.point) + n * (
            2 * radius[ref.bar_ids[1]] + clearance
        )
        hov.append(float(np.linalg.norm(np.asarray(v["tcp"]) - p)) * 1e3)

    def stats(x):
        return (
            {}
            if not x
            else {
                "median": float(np.median(x)),
                "p95": float(np.percentile(x, 95)),
                "max": float(np.max(x)),
            }
        )

    return {
        "global": g["status"],
        "pose_err_mm": te * 1e3,
        "pose_err_deg": re,
        "counts": report["counts"],
        "ok_err_mm": stats(errs),
        "false_ok": false_ok,
        "visits": len(report["visits"]),
        "hovered": len(hov),
        "unreachable": unreachable,
        "unreachable_detail": sorted(
            {v["result"] for v in report["visits"] if "tcp" not in v}
        ),
        "hover_err_mm": stats(hov),
        "timings_s": report.get("timings_s", {}),
    }


def main() -> int:
    rclpy.init()
    node = Smoke()
    ex = rclpy.executors.MultiThreadedExecutor(2)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        if not node.cli.wait_for_service(timeout_sec=120.0):
            print("loc-smoke: localize service not available")
            return 2
        if not node._got.wait(60.0):
            print("loc-smoke: no /sim/gt/cage")
            return 2
        time.sleep(3.0)  # let move_group receive the robot state
        fut = node.cli.call_async(Trigger.Request())
        done = threading.Event()
        fut.add_done_callback(lambda _f: done.set())
        if not done.wait(float(node.p["timeout"])):
            print("loc-smoke: localize timed out")
            return 3
        res = fut.result()
        try:
            report = json.loads(res.message)
        except json.JSONDecodeError:
            print(f"loc-smoke: localize failed: {res.message}")
            return 4
        out = evaluate(
            report,
            node.gt,
            float(node.p["hover_clearance"]),
            float(node.p["false_ok_mm"]),
        )
        print("LOC_SMOKE " + json.dumps(out))
        ok = (
            out["global"] == "OK"
            and not out["false_ok"]
            and out["hovered"] > 0
            and out["hover_err_mm"].get("max", 1e9) <= float(node.p["hover_max_mm"])
        )
        print("loc-smoke: " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    finally:
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
