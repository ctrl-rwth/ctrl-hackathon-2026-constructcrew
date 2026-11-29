import json
import urllib.request

from ctrl_weld.ui.server import UiServer
from ctrl_weld.ui.state import CrossingTable, parse_result, parse_visit_line


def test_parse_results_and_log_lines():
    assert parse_result("welded (mock)") == ("welded", "")
    assert parse_result("unreachable (out of reach)") == ("unreachable", "out of reach")
    assert parse_result("not welded (close-up SKIP: gap)") == (
        "not welded",
        "close-up SKIP: gap",
    )
    assert parse_visit_line(
        "visit 8/10: crossing 325 unreachable (no straight descent)"
    ) == (325, "unreachable", "no straight descent")
    assert parse_visit_line("global pose OK (score 0.5)") is None


def test_table_merges_job_report_and_live_lines():
    t = CrossingTable([1, 2, 3, 4], {1: "B2", 2: "B4", 3: "C3", 4: "D2"})
    t.apply_job({"done": [1]})
    t.apply_report({"visits": [{"id": 2, "result": "unreachable (out of reach)"}]})
    t.apply_lines(
        [
            "visit 1/3: crossing 1 unreachable (out of reach)",  # welded earlier: stays
            "visit 2/3: crossing 2 welded (mock)",  # reached from the new position
            "visit 3/3: crossing 3 not welded (close-up SKIP: gap)",
        ]
    )
    rows = {r["id"]: (r["label"], r["state"], r["reason"]) for r in t.rows()}
    assert rows == {
        1: ("B2", "welded", ""),
        2: ("B4", "welded", ""),
        3: ("C3", "not welded", "close-up SKIP: gap"),
        4: ("D2", "planned", ""),
    }
    assert t.counts()["welded"] == 2 and t.counts()["planned"] == 1


def test_server_serves_page_state_and_actions():
    calls = []
    srv = UiServer(
        lambda: {"rows": [], "busy": False},
        {"stop": lambda: calls.append("stop") or {"ok": True}},
        host="127.0.0.1",
        port=0,
    ).start()
    try:
        base = f"http://127.0.0.1:{srv.port}"
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Localize" in page
        assert json.loads(urllib.request.urlopen(base + "/api/state").read()) == {
            "rows": [],
            "busy": False,
        }
        req = urllib.request.Request(base + "/api/stop", method="POST")
        assert json.loads(urllib.request.urlopen(req).read()) == {"ok": True}
        assert calls == ["stop"]
    finally:
        srv.stop()
