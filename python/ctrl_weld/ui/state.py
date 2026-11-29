"""Crossing state for the operator UI, from the job file and the localize node.

Sources, newest wins per crossing:

- the job file (``done``: welded in any earlier round; the localize node's
  ``job_file``),
- the last round report (``/ctrl_weld/localize_report``, end of a round),
- live visit lines of the localize node log (``visit k/n: crossing <id> <result>``).

States: ``planned`` (not visited yet), ``welded``, ``not welded`` (close-up
rejected it), ``unreachable``, ``hovered`` (top-down test pose). The reason is
the text in brackets of the node's result, e.g. ``out of reach``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

STATES = ("planned", "welded", "not welded", "unreachable", "hovered")

_VISIT = re.compile(r"visit \d+/\d+: crossing (\d+) (.+)$")


def parse_result(result: str) -> tuple[str, str]:
    """``"unreachable (out of reach)"`` -> ``("unreachable", "out of reach")``."""
    text = result.strip()
    head, _, rest = text.partition(" (")
    reason = rest.removesuffix(")")
    if head.startswith("welded"):
        return "welded", ""
    if head in STATES:
        return head, reason
    return "unreachable" if "unreachable" in text else "not welded", reason or text


def parse_visit_line(line: str) -> tuple[int, str, str] | None:
    """Crossing id, state and reason from one localize log line, else None."""
    m = _VISIT.search(line.strip())
    if not m:
        return None
    state, reason = parse_result(m.group(2))
    return int(m.group(1)), state, reason


@dataclass
class CrossingTable:
    """Planned crossings (``ids`` in plan order) with labels and live state."""

    ids: list[int]
    labels: Mapping[int, str]
    state: dict[int, tuple[str, str]] = field(default_factory=dict)

    def apply_job(self, job: Mapping[str, Any] | None) -> None:
        for cid in (job or {}).get("done", []):
            self.state[int(cid)] = ("welded", "")

    def apply_report(self, report: Mapping[str, Any] | None) -> None:
        for v in (report or {}).get("visits", []):
            if "id" in v and "result" in v:
                self._set(int(v["id"]), *parse_result(str(v["result"])))

    def apply_lines(self, lines: Iterable[str]) -> None:
        for line in lines:
            hit = parse_visit_line(line)
            if hit is not None:
                self._set(*hit)

    def _set(self, cid: int, state: str, reason: str) -> None:
        # A crossing welded in any round stays welded.
        if self.state.get(cid, ("",))[0] == "welded" and state != "welded":
            return
        self.state[cid] = (state, reason)

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "id": cid,
                "label": self.labels.get(cid, str(cid)),
                "state": self.state.get(cid, ("planned", ""))[0],
                "reason": self.state.get(cid, ("planned", ""))[1],
            }
            for cid in self.ids
        ]

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(STATES, 0)
        for r in self.rows():
            out[r["state"]] += 1
        return out


__all__ = ["STATES", "CrossingTable", "parse_result", "parse_visit_line"]
