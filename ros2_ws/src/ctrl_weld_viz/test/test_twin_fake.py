"""End-to-end: twin_fake.launch.py (robot_state_publisher + fake sources + twin)
in ``save:`` mode for a few seconds, then read the .rrd back.

Runs in its own ROS domain so it does not see (or disturb) other graphs.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

RUN_S = 14.0  # s of fake data after the launch starts
LINK_1 = "world/robot/world/base_link/link_1"


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> Path:
    rrd = tmp_path_factory.mktemp("twin") / "twin_fake.rrd"
    env = dict(os.environ, ROS_DOMAIN_ID=str(150 + os.getpid() % 70))
    proc = subprocess.Popen(
        [
            "ros2",
            "launch",
            "ctrl_weld_viz",
            "twin_fake.launch.py",
            f"mode:=save:{rrd}",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        time.sleep(RUN_S)
        assert proc.poll() is None, proc.communicate()[0][-4000:]
        proc.send_signal(signal.SIGINT)  # launch forwards it to its nodes
        out, _ = proc.communicate(timeout=40)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    print(out[-6000:])
    assert "process has died" not in out, out[-4000:]
    assert rrd.exists() and rrd.stat().st_size > 100_000
    return rrd


def _query(rrd: Path, code: str) -> object:
    """Run a rerun.dataframe query with `python3` from PATH (the image venv).

    colcon runs this test with /usr/bin/python3, which has no rerun-sdk.
    """
    script = (
        "import json, sys, rerun as rr\n"
        "rec = rr.dataframe.load_recording(sys.argv[1])\n"
        "arg = sys.argv[2]\n" + code
    )
    return script


def _run(rrd: Path, code: str, arg: str = "") -> object:
    out = subprocess.run(
        ["python3", "-c", _query(rrd, code), str(rrd), arg],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)


def entity_paths(rrd: Path) -> set[str]:
    code = (
        "print(json.dumps(sorted({c.entity_path.lstrip('/') "
        "for c in rec.schema().component_columns()})))"
    )
    return set(_run(rrd, code))  # type: ignore[arg-type]


def rows(rrd: Path, contents: str) -> int:
    code = "print(rec.view(index='time', contents=arg).select().read_all().num_rows)"
    return int(_run(rrd, code, contents))  # type: ignore[arg-type]


def test_layers_present(recording: Path) -> None:
    paths = entity_paths(recording)
    expected = {
        LINK_1,  # robot transforms
        "world/camera",
        "world/camera/image",  # Pinhole
        "world/camera/image/rgb",
        "world/camera/image/depth",
        "world/cloud",
        "world/gt/cage/bars",
        "world/gt/cage/crossings",
        "world/gt/contacts",
        "world/cage/bars",
        "world/cage/crossings",
        "world/cage/crossings_unknown",
        "world/scan_cloud",
        "world/plan/tcp",
        "metrics/crossings/open",
        "metrics/contacts",
    }
    assert expected <= paths, sorted(expected - paths)
    assert any(p.startswith("world/plan_ghost/") for p in paths)


def test_robot_moves_and_camera_streams(recording: Path) -> None:
    # joint_state_hz = 30 over several seconds; camera_hz = 5.
    assert rows(recording, LINK_1) > 50
    assert rows(recording, "world/camera/image/depth") > 5
    assert rows(recording, "world/cage/crossings") > 2
