"""Fast opening threat evaluation on the staggered TFT combat board."""
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from functools import lru_cache
from time import perf_counter

from core.schema.models import UnitSnapshot


CELLS = tuple(f"{row},{col}" for row in range(4) for col in range(7))


def axial(row: int, col: int) -> tuple[int, int]:
    return col - (row - (row & 1)) // 2, row


def _distance(a, b):
    q, r = a[0] - b[0], a[1] - b[1]
    return max(abs(q), abs(r), abs(q + r))


def _xy(q, r):
    return q + r / 2, r * sqrt(3) / 2


AXIAL = tuple(axial(row, col) for row in range(8) for col in range(7))
DIST = tuple(tuple(_distance(a, b) for b in AXIAL) for a in AXIAL)
XY = tuple(_xy(*point) for point in AXIAL)
INDEX = {cell: i for i, cell in enumerate(CELLS)}


@dataclass(frozen=True, slots=True)
class UnitTactics:
    role: str = "fighter"
    power: float = 1
    reach: int = 1
    pattern: str = ""
    jumps: bool = False
    zephyr: bool = False
    aura: float = 0

    def __post_init__(self):
        if self.role not in {"tank", "carry", "fighter", "support"} or self.pattern not in {"", "line", "cone"}:
            raise ValueError("invalid unit role or attack geometry")
        if not isfinite(self.power) or self.power <= 0 or not 1 <= self.reach <= 8 or not isfinite(self.aura) or self.aura < 0:
            raise ValueError("invalid positioning attributes")


@dataclass(frozen=True, slots=True)
class ThreatField:
    focus: tuple[float, ...]
    line: tuple[float, ...]
    cone: tuple[float, ...]
    dive: tuple[float, ...]
    airborne: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Formation:
    board: dict[str, UnitSnapshot]
    value: float


def _enemy_cell(index):
    return 55 - index


@lru_cache(maxsize=16384)
def _lane(enemy, target, cell, *, cone=False):
    if cell == target:
        return True
    sx, sy = XY[enemy]
    tx, ty = XY[target]
    cx, cy = XY[cell]
    dx, dy = tx - sx, ty - sy
    vx, vy = cx - sx, cy - sy
    dot = dx * vx + dy * vy
    if dot <= 0:
        return False
    if cone:
        return DIST[enemy][cell] <= DIST[enemy][target] + 2 and dot * dot >= .68 * (dx * dx + dy * dy) * (vx * vx + vy * vy)
    return abs(dx * vy - dy * vx) <= .60 * sqrt(dx * dx + dy * dy) and DIST[enemy][cell] <= DIST[enemy][target] + 3


def default_tactics(cell):
    row = INDEX[cell] // 7
    return UnitTactics("tank" if row == 3 else "carry" if row == 0 else "fighter", reach=4 if row == 0 else 1)


def _infer(cell, unit, roster):
    supplied = roster.get(unit.apiName)
    items = tuple(item.casefold() for item in unit.items)
    power_bonus = (unit.stars - 1) * .45 + len(items) * .15
    airborne = any("zephyr" in item for item in items)
    aura = .6 if any(token in item for item in items for token in ("locket", "zeke", "chalice")) else 0
    base = supplied if supplied is not None else default_tactics(cell)
    return replace(base, power=base.power + power_bonus, zephyr=airborne or base.zephyr, aura=max(base.aura, aura))


class Opening:
    def __init__(self, own, opponent, roster):
        self.own = tuple(sorted(own))
        self.units = tuple(own[cell] for cell in self.own)
        self.roles = tuple(_infer(cell, own[cell], roster) for cell in self.own)
        self.enemies = tuple((_enemy_cell(INDEX[cell]), _infer(cell, opponent[cell], roster)) for cell in sorted(opponent))
    def field(self, cells, *, full=True):
        focus, line, cone, dive, airborne = ([0.] * 28 for _ in range(5))
        tiles = range(28) if full else cells
        if cells:
            for start, unit in self.enemies:
                distances = DIST[start]
                target = min(cells, key=lambda i: (distances[i], i))
                if unit.jumps:
                    col = start % 7
                    target = min(cells, key=lambda i: (i // 7, abs(i % 7 - col), i))
                    for i in tiles:
                        dive[i] += unit.power * (1 if i == target else .45 if DIST[target][i] == 1 else 0)
                else:
                    focus[target] += unit.power
                if unit.zephyr:
                    airborne[55 - start] += unit.power
                if unit.pattern in {"line", "cone"}:
                    destination = line if unit.pattern == "line" else cone
                    for i in tiles:
                        if _lane(start, target, i, cone=unit.pattern == "cone"):
                            destination[i] += unit.power
        return ThreatField(tuple(focus), tuple(line), tuple(cone), tuple(dive), tuple(airborne))

    def score(self, cells):
        if not cells:
            return 0.
        field = self.field(cells, full=False)
        value = 0.
        for index, (cell, unit) in enumerate(zip(cells, self.roles, strict=True)):
            row = cell // 7
            carry = unit.role == "carry"
            tank = unit.role == "tank"
            value += (.42 * row if tank else -.23 * row if carry and unit.reach > 1 else .08 * row)
            value += field.focus[cell] * (.44 if tank else -.88 if carry else -.38)
            value -= (field.line[cell] * .67 + field.cone[cell] * .72 + field.dive[cell] * 1.55
                      + field.airborne[cell] * 3.5) * (1.28 if carry else .62 if tank else .88)
            if unit.aura:
                value += unit.aura * sum(1.25 if other.role == "carry" else .65
                                         for j, other in enumerate(self.roles)
                                         if index != j and DIST[cell][cells[j]] == 1)
        return value

    def layout(self, cells):
        return {CELLS[cell]: unit for cell, unit in zip(cells, self.units, strict=True)}


def shortlist(own, opponent, roster, *, limit=5, budget_s=.004):
    if not 1 <= limit <= 6:
        raise ValueError("positioning shortlist accepts 1–6 formations")
    end = perf_counter() + budget_s
    opening = Opening(own, opponent, roster)
    initial = tuple(INDEX[cell] for cell in opening.own)
    if not initial:
        return ()
    values = {initial: opening.score(initial)}

    def score(candidate):
        if candidate not in values:
            values[candidate] = opening.score(candidate)
        return values[candidate]

    score(tuple(7 * (cell // 7) + 6 - cell % 7 for cell in initial))
    order = sorted(range(len(initial)), key=lambda i: (opening.roles[i].role != "carry", i))
    for _ in range(2):
        seed = max(values, key=values.get)
        occupied = set(seed)
        for i in order:
            for j in range(len(seed)):
                if j == i or (j < i and opening.roles[j].role == opening.roles[i].role):
                    continue
                swap = list(seed)
                swap[i], swap[j] = swap[j], swap[i]
                score(tuple(swap))
                if perf_counter() >= end:
                    break
            if perf_counter() >= end:
                break
            row = seed[i] // 7
            moves = (0, 6, 21, 27, 7, 13, 14, 20, row * 7 + 3, 3, 24)
            for new in moves:
                if new in occupied:
                    continue
                move = list(seed)
                move[i] = new
                score(tuple(move))
                if perf_counter() >= end:
                    break
            if perf_counter() >= end:
                break
        if perf_counter() >= end:
            break
    ranked = sorted(values, key=lambda key: (-values[key], key))
    return tuple(Formation(opening.layout(cells), values[cells]) for cells in ranked[:limit])
