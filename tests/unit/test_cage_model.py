from pathlib import Path

import numpy as np
import pytest
from ctrl_weld.cage import Bar, Cage, Crossing, CrossingState, TieWire, WeldBead


def _cage() -> Cage:
    bars = [
        Bar(0, [[0, 0, 0], [1, 0, 0]], 0.006, "grid_x"),
        Bar(1, [[0.5, -0.5, 0.012], [0.5, 0.5, 0.012]], 0.006, "grid_y"),
    ]
    crossings = [
        Crossing(0, (0, 1), [0.5, 0, 0.006], [2, 0, 0], [0, 1, 0], [0, 0, 1], "tied")
    ]
    wires = [TieWire(0, [[0.49, 0, 0.0], [0.51, 0, 0.012]])]
    return Cage(bars, crossings, wires, meta={"seed": 3})


def test_normalizes_directions() -> None:
    c = _cage().crossings[0]
    assert np.allclose(c.dir_a, [1, 0, 0])
    assert c.state is CrossingState.TIED


def test_json_roundtrip(tmp_path: Path) -> None:
    cage = _cage()
    path = tmp_path / "cage.json"
    cage.save(path)
    loaded = Cage.load(path)
    assert loaded.meta == {"seed": 3}
    assert np.allclose(loaded.bars[1].points, cage.bars[1].points)
    assert loaded.crossings[0].bar_ids == (0, 1)
    assert loaded.crossings_in(CrossingState.TIED)[0].id == 0
    assert loaded.bar(1).length == pytest.approx(1.0)


def test_invalid_bar_rejected() -> None:
    with pytest.raises(ValueError):
        Bar(0, [[0, 0, 0]], 0.006)
    with pytest.raises(ValueError):
        Bar(0, [[0, 0, 0], [1, 0, 0]], 0.0)


def test_weld_bead_roundtrip(tmp_path: Path) -> None:
    cage = _cage()
    axes = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)
    cage.weld_beads.append(WeldBead(0, [0.5, 0, 0.008], [0.01, 0.008, 0.004], axes))
    path = tmp_path / "cage.json"
    cage.save(path)
    loaded = Cage.load(path)
    assert len(loaded.weld_beads) == 1
    bead = loaded.weld_beads[0]
    assert bead.crossing_id == 0
    assert np.allclose(bead.center, [0.5, 0, 0.008])
    assert np.allclose(bead.radii, [0.01, 0.008, 0.004])
    assert np.allclose(bead.axes, axes)


def test_weld_beads_backward_compatible() -> None:
    d = _cage().to_dict()
    del d["weld_beads"]
    loaded = Cage.from_dict(d)
    assert loaded.weld_beads == []
    assert np.allclose(WeldBead(1, [0, 0, 0], [1, 1, 1]).axes, np.eye(3))
    with pytest.raises(ValueError):
        WeldBead(1, [0, 0, 0], [0.01, 0.0, 0.01])
