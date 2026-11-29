"""UI server against a FakeCell executor (real HTTP on an ephemeral port)."""

import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.job import JobParams
from ctrl_weld.job.executor import Executor, FakeCell
from ctrl_weld.ui.__main__ import settings
from ctrl_weld.ui.backend import Backend
from ctrl_weld.ui.server import I18N, STATIC, serve


@pytest.fixture
def ui(tmp_path):
    T = np.asarray(generate_from_config("st1000_stl", 0).T_world_cage)
    ex = Executor(FakeCell(T, reach=1.25))
    params = JobParams.load("default")
    b = Backend(
        ex,
        params=params,
        cage_template="st1000_ifc",
        jobs_dir=tmp_path,
        camera_jpeg=lambda: b"\xff\xd8jpg",
    )
    ex.start_thread()
    srv = serve(b, port=0, settings=settings({}, params, mode="FAKE"))
    yield f"http://127.0.0.1:{srv.server_address[1]}", ex
    srv.shutdown()
    ex.shutdown()


def _req(url, data=None, ctype="application/json"):
    r = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                               headers={"Content-Type": ctype} if data is not None else {})  # fmt: skip
    try:
        with urllib.request.urlopen(r, timeout=30) as f:
            return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _wait(base, state, timeout=30):
    for _ in range(int(timeout / 0.05)):
        _, v = _req(f"{base}/api/view")
        if v["state"] == state:
            return v
        time.sleep(0.05)
    raise AssertionError(f"state {v['state']} != {state}")


def test_page_and_static(ui) -> None:
    base, _ = ui
    with urllib.request.urlopen(base + "/") as f:
        assert b"app.js" in f.read()
    with urllib.request.urlopen(base + "/static/app.js") as f:
        assert f.headers["Content-Type"].startswith("text/javascript")
    _, cfg = _req(base + "/config.json")
    assert cfg["allowed"]["no_job"] == ["load"]


def test_full_flow_over_http(ui) -> None:
    base, _ = ui
    assert _req(f"{base}/api/start", b"{}")[0] == 409  # nothing loaded
    ifc = (STATIC.parents[3] / "assets/cages/ST1000.ifc").read_bytes()
    code, prev = _req(
        f"{base}/api/job/preview?filename=ST1000.ifc&faces=top",
        ifc,
        "application/octet-stream",
    )
    assert code == 200, prev
    assert prev["scenarios"]["A"]["robot_weld"] == 68 and prev["faces"] == [
        "bottom",
        "top",
    ]
    code, r = _req(
        f"{base}/api/job?filename=ST1000.ifc&faces=top&scenario=A",
        ifc,
        "application/octet-stream",
    )
    assert code == 200 and r["name"] == "ST1000_A_top"
    v = _wait(base, "planned")
    assert len(v["job"]["crossings"]) == 374
    code, geo = _req(f"{base}/api/geometry")
    assert code == 200 and geo["job"] == "ST1000_A_top"
    assert len(geo["bars"]) == 28 and len(geo["crossings"]) == 374
    assert {str(c["id"]) for c in v["job"]["crossings"]} == geo["crossings"].keys()
    assert _req(f"{base}/api/localize", b"")[0] == 200
    _wait(base, "ready")
    assert _req(f"{base}/api/start", b"{}")[0] == 200
    v = _wait(base, "move_robot")
    assert v["out_of_reach"]
    tie = next(c["id"] for c in v["job"]["crossings"] if c["status"] == "tie_hand")
    assert _req(f"{base}/api/crossings/{tie}/tied", b"")[0] == 200
    assert _req(f"{base}/api/hand_over", b"")[0] == 200
    v = _wait(base, "done")
    assert v["job"]["report"]["status"]["tied"] == 1
    assert _req(f"{base}/api/crossings/tied", b"")[0] == 200  # all the rest
    _, v = _req(f"{base}/api/view")
    st = v["job"]["report"]["status"]
    assert st["tie_hand"] == 0 and st["tied"] > 1


def test_bad_uploads(ui) -> None:
    base, _ = ui
    code, e = _req(
        f"{base}/api/job/preview?filename=x.ifc",
        b"not an ifc",
        "application/octet-stream",
    )
    assert code == 400 and e["error"] == "ifc.invalid"
    code, e = _req(f"{base}/api/job/preview", b"", "application/octet-stream")
    assert code == 400 and e["error"] == "ifc.empty"
    code, e = _req(
        f"{base}/api/job?scenario=Z", json.dumps({"cage": "st1000_stl"}).encode()
    )
    assert code == 400 and e["error"] == "job.bad_scenario"


def test_faces_with_hash_in_the_label(ui) -> None:
    """The stepped cage has two top faces, "top" and "top#2" (sent URL-encoded)."""
    base, _ = ui
    ifc = (STATIC.parents[3] / "assets/cages/STEP.ifc").read_bytes()
    code, prev = _req(
        f"{base}/api/job/preview?filename=STEP.ifc", ifc, "application/octet-stream"
    )
    assert code == 200 and prev["face_counts"] == {
        "-x": 33, "bottom": 176, "top": 88, "top#2": 88
    }  # fmt: skip
    assert len(prev["crossing_faces"]) == 385 and len(prev["geometry"]["bars"]) == 30
    q = "filename=STEP.ifc&faces=top%2Ctop%232&scenario=A"
    code, r = _req(f"{base}/api/job?{q}", ifc, "application/octet-stream")
    assert code == 200 and r["name"] == "STEP_A_top-top2"
    v = _wait(base, "planned")
    assert sorted(v["job"]["faces"]) == ["top", "top#2"]
    roles = {c["label"] for c in v["job"]["crossings"] if c["role"] != "untouched"}
    assert roles == {"top", "top#2"}


def test_geometry_without_job(ui) -> None:
    base, _ = ui
    assert _req(f"{base}/api/geometry") == (
        200,
        {"job": None, "bars": [], "crossings": {}},
    )


def test_cage_geometry_is_in_the_cage_frame() -> None:
    from ctrl_weld.cage.model import Bar, Cage, Crossing
    from ctrl_weld.ui.backend import cage_geometry

    bars = [
        Bar(0, np.array([[0.0, 0, 0], [1, 0, 0]]), 0.006),
        Bar(1, np.array([[0.5, -0.5, 0.012], [0.5, 0.5, 0.012]]), 0.006),
    ]
    c = Crossing(7, (0, 1), (0.5, 0, 0.006), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    T = np.eye(4)
    T[0, 3] = 2.0  # the world placement must not leak into the view
    g = cage_geometry(Cage(bars, [c], T_world_cage=T))
    assert g["bars"][1] == {
        "id": 1,
        "r": 0.006,
        "pts": [[0.5, -0.5, 0.012], [0.5, 0.5, 0.012]],
    }
    assert g["crossings"] == {"7": [0.5, 0.0, 0.006]}


def test_events_stream(ui) -> None:
    base, _ = ui
    with urllib.request.urlopen(base + "/api/events", timeout=10) as f:
        line = f.readline()
        while not line.startswith(b"data:"):
            line = f.readline()
    assert json.loads(line[5:])["state"] == "no_job"


def test_i18n_keys_match_and_cover_the_page() -> None:
    en = json.loads((I18N / "en.json").read_text())
    de = json.loads((I18N / "de.json").read_text())
    assert en.keys() == de.keys()
    import re

    page = "".join(
        (STATIC / f).read_text() for f in ("index.html", "app.js", "view3d.js")
    )
    used = set(re.findall(r'data-i18n="([a-z0-9_.]+)"', page)) | set(
        re.findall(r'\bt\("([a-z0-9_.]+)"', page)
    )
    assert used <= en.keys(), used - en.keys()
    from ctrl_weld.job.executor import State
    from ctrl_weld.job.job import Reason, Status

    for prefix, enum in (("state", State), ("status", Status), ("reason", Reason)):
        assert {f"{prefix}.{x.value}" for x in enum} <= en.keys()
