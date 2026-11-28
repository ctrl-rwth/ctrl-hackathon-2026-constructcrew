"""Tie/weld split: who connects which crossing (``docs/challenge.md`` 5.3).

Every crossing falls in exactly one of four classes of its face: edge or
inner, times checkerboard parity (``GridIndex.even``). A group in the config
is a union of those classes:

=============  ===================================
group          classes
=============  ===================================
``all``        every crossing of the face
``edge``       edge_even + edge_odd
``inner``      inner_even + inner_odd
``edge_even``  edge, (i + j) even (hits the corners)
``edge_odd``   edge, (i + j) odd
``inner_even`` inner, (i + j) even
``inner_odd``  inner, (i + j) odd
=============  ===================================

A split rule lists ``tie`` groups (workers tie by hand) and ``weld`` groups
(robot welds); everything else stays untouched. Tie and weld groups must not
share a class, so a crossing never has two roles.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from ctrl_weld.job.grid import GridIndex

_CLASSES = ("edge_even", "edge_odd", "inner_even", "inner_odd")
GROUPS: dict[str, frozenset[str]] = {
    "all": frozenset(_CLASSES),
    "edge": frozenset({"edge_even", "edge_odd"}),
    "inner": frozenset({"inner_even", "inner_odd"}),
    **{c: frozenset({c}) for c in _CLASSES},
}


class Role(str, Enum):
    """Who connects a crossing in the plan."""

    TIE_HAND = "tie_hand"  # workers tie it with wire
    ROBOT_WELD = "robot_weld"  # the robot welds it
    UNTOUCHED = "untouched"  # left open (wire practice: every other inner crossing)


def crossing_class(g: GridIndex) -> str:
    return f"{'edge' if g.edge else 'inner'}_{'even' if g.even else 'odd'}"


@dataclass(frozen=True)
class SplitRule:
    tie: tuple[str, ...]
    weld: tuple[str, ...]

    def __post_init__(self) -> None:
        for g in (*self.tie, *self.weld):
            if g not in GROUPS:
                raise ValueError(
                    f"unknown crossing group {g!r}; known: {sorted(GROUPS)}"
                )
        both = self.tie_classes & self.weld_classes
        if both:
            raise ValueError(
                f"split rule ties and welds the same crossings: {sorted(both)} "
                f"(tie {list(self.tie)}, weld {list(self.weld)})"
            )

    @property
    def tie_classes(self) -> frozenset[str]:
        return frozenset().union(*(GROUPS[g] for g in self.tie))

    @property
    def weld_classes(self) -> frozenset[str]:
        return frozenset().union(*(GROUPS[g] for g in self.weld))

    @classmethod
    def from_dict(cls, d: dict) -> SplitRule:
        unknown = set(d) - {"tie", "weld"}
        if unknown:
            raise ValueError(f"split rule: unknown keys {sorted(unknown)}")
        return cls(tuple(d.get("tie", ())), tuple(d.get("weld", ())))

    def to_dict(self) -> dict[str, list[str]]:
        return {"tie": list(self.tie), "weld": list(self.weld)}


def plan_split(
    index: dict[int, GridIndex], rule: SplitRule, faces: Sequence[str] = ()
) -> dict[int, Role]:
    """Role of every indexed crossing. ``faces`` limits the plan (labels; () = all)."""
    unknown = set(faces) - {g.label for g in index.values()}
    if unknown:
        known = sorted({g.label for g in index.values()})
        raise ValueError(f"unknown faces {sorted(unknown)}; this cage has {known}")
    tie, weld = rule.tie_classes, rule.weld_classes
    roles: dict[int, Role] = {}
    for cid, g in index.items():
        cls = crossing_class(g)
        if faces and g.label not in faces:
            roles[cid] = Role.UNTOUCHED
        elif cls in tie:
            roles[cid] = Role.TIE_HAND
        elif cls in weld:
            roles[cid] = Role.ROBOT_WELD
        else:
            roles[cid] = Role.UNTOUCHED
    return roles


def count_roles(roles: Iterable[Role]) -> dict[str, int]:
    out = {r.value: 0 for r in Role}
    for r in roles:
        out[r.value] += 1
    return out


__all__ = ["GROUPS", "Role", "SplitRule", "count_roles", "crossing_class", "plan_split"]
