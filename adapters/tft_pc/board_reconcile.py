"""Fuse 2D/3D observations and solve a small constrained MAP assignment."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import isfinite, log

import numpy as np

from core.schema.models import UnitSnapshot


@dataclass(frozen=True, slots=True)
class Candidate:
    unit: UnitSnapshot
    probability: float

    def __post_init__(self):
        if not isfinite(self.probability) or not 0 < self.probability <= 1:
            raise ValueError("candidate probability must be in (0, 1]")


class CellVotes:
    def __init__(self, frames=3):
        if not 3 <= frames <= 5:
            raise ValueError("vote window must have 3–5 frames")
        self.window = deque(maxlen=frames)

    def append(self, cells):
        self.window.append(cells)
        if len(self.window) < self.window.maxlen:
            return {}
        result = {}
        occurrences = Counter(cell for sample in self.window for cell in sample)
        minimum = (len(self.window) + 1) // 2
        for cell in sorted(cell for cell, count in occurrences.items() if count >= minimum):
            totals = defaultdict(float)
            for sample in self.window:
                for candidate in sample.get(cell, ()):
                    unit = candidate.unit
                    totals[(unit.apiName, unit.stars, unit.items)] += candidate.probability
            options = sorted(totals.items(), key=lambda entry: (-entry[1], entry[0]))
            result[cell] = tuple(Candidate(UnitSnapshot(apiName=api, stars=stars, items=items),
                                          weight / occurrences[cell])
                                 for (api, stars, items), weight in options[:4])
        return result


def reconcile(cells, *, previous, traits_by_api, trait_counts=None, capacity=None, inventory=None, emblem_traits=None):
    """Return one unit per anchored cell or None when trusted observations disagree."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    if not cells:
        return None
    board_cells = {cell for cell in cells if not cell.startswith("bench:")}
    if capacity is not None and len(board_cells) > capacity:
        return None
    if any(not options for options in cells.values()):
        return None
    choices = [(cell, candidate) for cell, candidates in cells.items() for candidate in candidates]
    scores = [-log(candidate.probability) - .25 * (previous.get(cell) == candidate.unit)
              for cell, candidate in choices]
    rows = []
    for cell in cells:
        rows.append(({index: 1 for index, (key, _) in enumerate(choices) if key == cell}, 1, 1))
    if trait_counts is not None:
        membership = defaultdict(list)
        emblems = emblem_traits or {}
        for index, (cell, candidate) in enumerate(choices):
            if cell not in board_cells:
                continue
            unit = candidate.unit
            traits = set(traits_by_api.get(unit.apiName, ()))
            traits.update(trait for item in unit.items for trait in emblems.get(item, ()))
            for trait in traits.intersection(trait_counts):
                membership[unit.apiName, trait].append(index)
        presence = {}
        for key, indexes in membership.items():
            presence[key] = var = len(scores)
            scores.append(0)
            rows.append(({**dict.fromkeys(indexes, 1), var: -1}, 0, np.inf))
            rows.append(({**dict.fromkeys(indexes, 1), var: -len(indexes)}, -np.inf, 0))
        for name, amount in trait_counts.items():
            rows.append(({var: 1 for api, var in presence.items() if api[1] == name}, amount, amount))
    if inventory is not None:
        for item, maximum in inventory.items():
            rows.append(({i: candidate.unit.items.count(item) for i, (_, candidate) in enumerate(choices)
                          if item in candidate.unit.items}, 0, maximum))
    matrix = lil_matrix((len(rows), len(scores)), dtype=float)
    for row, (values, _, _) in enumerate(rows):
        for column, value in values.items():
            matrix[row, column] = value
    result = milp(scores, integrality=np.ones(len(scores)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix.tocsc(), [r[1] for r in rows], [r[2] for r in rows]),
                  options={"time_limit": .08})
    if not result.success:
        return None
    return {cell: candidate.unit for (cell, candidate), selected in zip(choices, result.x[:len(choices)], strict=True)
            if selected > .5}


class StableWindow:
    """Run once at early and late preparation windows, or when a scouted player changes."""
    def __init__(self):
        self.scope = None
        self.started = 0
        self.completed = set()

    def observe(self, scope, timestamp_ms, prep_seconds_left):
        if self.scope != scope:
            self.scope, self.started, self.completed = scope, timestamp_ms, set()
        if scope[0] == "scout":
            name = "scout" if timestamp_ms - self.started >= 100 else None
        elif prep_seconds_left is not None and prep_seconds_left <= 2.5:
            name = "late"
        else:
            name = "early" if timestamp_ms - self.started >= 2000 else None
        return name if name not in self.completed else None

    def mark(self, name):
        self.completed.add(name)
