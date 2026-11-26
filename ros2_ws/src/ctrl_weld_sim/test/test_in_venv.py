"""Run the ctrl_weld_sim tests with the image venv interpreter.

colcon runs pytest with ``/usr/bin/python3``, which cannot import mujoco
(installed in ``/opt/venv``). The real tests live in ``venv_*.py`` and run in
a subprocess with the ``python3`` on PATH (the venv, which also sees rclpy),
in a private ROS domain.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _venv_python() -> str:
    exe = shutil.which("python3")
    if exe is None:  # pragma: no cover
        pytest.skip("no python3 on PATH")
    probe = subprocess.run(
        [exe, "-c", "import mujoco, rclpy"], check=False, capture_output=True
    )
    if probe.returncode != 0:
        pytest.skip(f"{exe} cannot import mujoco + rclpy (run inside the Docker image)")
    return exe


@pytest.mark.parametrize("module", ["venv_convert.py", "venv_sim_node.py"])
def test_venv(module: str) -> None:
    env = dict(os.environ, ROS_DOMAIN_ID=str(100 + os.getpid() % 50))
    proc = subprocess.run(
        [
            _venv_python(),
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            str(HERE / module),
        ],
        cwd=HERE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    sys.stdout.write(proc.stdout[-6000:])
    sys.stderr.write(proc.stderr[-3000:])
    assert proc.returncode == 0, proc.stdout[-3000:]
