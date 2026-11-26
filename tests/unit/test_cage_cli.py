from pathlib import Path

import numpy as np
import pytest
from ctrl_weld.cage import Bar, Cage
from ctrl_weld.cage.generate import main as cli_main
from ctrl_weld.cage.mesh import cage_mesh


def test_cli_writes_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "beam.json"
    stl = tmp_path / "beam.stl"
    assert (
        cli_main(
            ["--config", "beam", "--seed", "3", "--out", str(out), "--stl", str(stl)]
        )
        == 0
    )
    line = capsys.readouterr().out.strip()
    assert line.startswith("beam seed=3: 13 bars, 42 crossings (")
    assert "open" in line and "tied" in line and "welded" in line
    assert Cage.load(out).meta["seed"] == 3
    assert stl.stat().st_size > 0


def test_mesh_bounds_cover_bars() -> None:
    cage = Cage(
        bars=[Bar(0, [[0, 0, 0], [0.5, 0, 0], [0.5, 0.2, 0]], 0.01)], crossings=[]
    )
    mesh = cage_mesh(cage)
    assert np.allclose(
        mesh.bounds, [[-0.01, -0.01, -0.01], [0.51, 0.21, 0.01]], atol=1e-3
    )
    cage.T_world_cage[:3, 3] = [1.0, 0.0, 0.0]
    assert cage_mesh(cage, world=True).bounds[0, 0] == pytest.approx(0.99, abs=1e-3)
