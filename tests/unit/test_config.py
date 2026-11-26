from pathlib import Path

import pytest
from ctrl_weld.config import config_path, load_config


def test_load_by_path(tmp_path: Path) -> None:
    path = tmp_path / "x.yaml"
    path.write_text("a: 1\n")
    assert load_config("robot", path) == {"a": 1}


def test_unknown_name_lists_available() -> None:
    with pytest.raises(FileNotFoundError, match="available"):
        config_path("camera", "does_not_exist")


def test_non_mapping_rejected(tmp_path: Path) -> None:
    path = tmp_path / "x.yaml"
    path.write_text("- 1\n")
    with pytest.raises(TypeError):
        load_config("robot", path)
