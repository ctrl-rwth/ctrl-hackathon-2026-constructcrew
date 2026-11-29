"""Stepped test cage (assets/cages/STEP.ifc) and outward normals on concave faces."""

from collections import Counter

import numpy as np
import pytest
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.importer import free_side
from ctrl_weld.cage.stepped import stepped_cage
from ctrl_weld.config import REPO_ROOT
from ctrl_weld.job.grid import index_crossings

pytest.importorskip("ifcopenshell")
from ctrl_weld.cage.ifc import write_ifc

STEP_IFC = REPO_ROOT / "assets/cages/STEP.ifc"


@pytest.fixture(scope="module")
def step():
    return generate_from_config("step_ifc", 0)


def test_step_ifc_file_is_current(tmp_path) -> None:
    """assets/cages/STEP.ifc is what `make ifc-step` writes."""
    out = write_ifc(stepped_cage(), tmp_path / "STEP.ifc", name="STEP")
    assert out.read_bytes() == STEP_IFC.read_bytes()


def test_step_faces_and_counts(step) -> None:
    idx = index_crossings(step)
    assert Counter(g.label for g in idx.values()) == {
        "top": 88,  # high part (larger offset first)
        "top#2": 88,  # low part
        "bottom": 176,
        "-x": 33,  # riser, facing the low part
    }
    high = [c for c in step.crossings if idx[c.id].label == "top"]
    low = [c for c in step.crossings if idx[c.id].label == "top#2"]
    assert min(c.point[2] for c in high) > max(c.point[2] for c in low) + 0.25


def test_riser_normals_point_out_of_the_concave_corner(step) -> None:
    """Away from the cage centre would point into the high block (+x)."""
    idx = index_crossings(step)
    riser = [c for c in step.crossings if idx[c.id].label == "-x"]
    for c in riser:
        assert c.normal @ np.array([-1.0, 0.0, 0.0]) > 0.99
        inner, outer = (step.bar(b) for b in c.bar_ids)
        # the outer bar (longitudinal loop) is further out along -x
        assert outer.points[:, 0].min() < inner.points[:, 0].min()


def test_free_side() -> None:
    p, n = np.zeros(3), np.array([0.0, 0.0, 1.0])
    below = np.array([[0.0, 0.0, -0.2], [0.5, 0.0, 0.3]])  # second point off the line
    assert free_side(p, n, below) == 1
    assert free_side(p, -n, below) == -1
    assert free_side(p, n, np.array([[0.0, 0.0, 0.2], [0.0, 0.0, -0.2]])) == 0
    assert free_side(p, n, np.array([[0.0, 0.0, 0.01]])) == 0  # within `near`: ignored
