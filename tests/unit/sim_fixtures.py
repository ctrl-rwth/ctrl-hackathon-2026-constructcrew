"""Shared skip logic for MuJoCo cell tests (need xacro + the ABB description)."""

from __future__ import annotations

import pytest
from ctrl_weld.description import package_share_dir, xacro_available


def abb_available() -> bool:
    try:
        package_share_dir("abb_crb15000_support")
    except FileNotFoundError:
        return False
    return True


needs_cell = pytest.mark.skipif(
    not (xacro_available() and abb_available()),
    reason="xacro / abb_crb15000_support not available (run in Docker)",
)
