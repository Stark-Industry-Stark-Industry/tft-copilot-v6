"""Timed combat refinement and exact small zero-sum defense games."""
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import combinations
from math import exp, isfinite
from time import perf_counter

from core.combat.evaluator import Backend, CombatBoard, CombatEstimate, CombatEvaluator, CombatPair
from core.combat.positioning import DIST, INDEX, Opening, UnitTactics, default_tactics, shortlist
from core.schema.models import UnitSnapshot


def _solve_linear(a, b):
    rows = [list(row) + [value] for row, value in zip(a, b, strict=True)]
    size = len(rows)
    for column in range(size):
        pivot = max(range(column, size), key=lambda i: abs(rows[i][column]))
        if abs(rows[pivot][column]) < 1e-10:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        leading = rows[column][column]
        for j in range(column, size + 1):
            rows[column][j] /= leading
        for i in range(size):
            if i == column:
                continue
            multiple = rows[i][column]
            for j in range(column, size + 1):
                rows[i][j] -= multiple * rows[column][j]
    return [row[-1] for row in rows]


def maximin(matrix: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], float]:
    """Enumerate basic feasible solutions to max v with pP >= v and sum(p)=1."""
    if not matrix or not 1 <= len(matrix) <= 6 or not 1 <= len(matrix[0]) <= 4:
        raise ValueError("payoffs require 1–6 formations and 1–4 responses")
    rows, cols = len(matrix), len(matrix[0])
    if any(len(row) != cols or any(not isfinite(x) or not 0 <= x <= 1 for x in row) for row in matrix):
        raise ValueError("payoffs must be rectangular probabilities")
    independent = tuple(tuple(row[j] for row in matrix) for j in range(cols))
    strongest = max(range(rows), key=lambda i: min(matrix[i]))
    best = tuple(float(i == strongest) for i in range(rows))
    value = min(matrix[strongest])
    for size in range(2, min(rows, cols) + 1):
        for support in combinations(range(rows), size):
            for tight in combinations(range(cols), size):
                system = [[1.] * size + [0.]]
                system.extend([independent[j][i] for i in support] + [-1.] for j in tight)
                solved = _solve_linear(system, [1.] + [0.] * size)
                if solved is None or min(solved[:-1]) < -1e-8:
                    continue
                weights = [max(0., x) for x in solved[:-1]]
                total = sum(weights)
                if total <= 0:
                    continue
                weights = [x / total for x in weights]
                guarantee = min(sum(column[i] * w for i, w in zip(support, weights, strict=True))
                                for column in independent)
                if guarantee > value + 1e-9:
                    result = dict(zip(support, weights, strict=True))
                    best, value = tuple(result.get(i, 0.) for i in range(rows)), guarantee
    return best, value


def opponent_variants(board):
    variants = [board]
    signatures = {tuple(sorted((cell, unit.apiName, unit.stars, unit.items) for cell, unit in board.items()))}
    for rows in (range(4), (0, 1), (2, 3)):
        variant = {f"{cell[0]},{6 - int(cell[-1])}" if int(cell[0]) in rows else cell: unit
                   for cell, unit in board.items()}
        key = tuple(sorted((cell, unit.apiName, unit.stars, unit.items) for cell, unit in variant.items()))
        if key not in signatures:
            variants.append(variant)
            signatures.add(key)
    return tuple(variants)


class OpeningProxy:
    """Position-sensitive CPU substitute for sets without a calibrated Tick engine."""
    def __init__(self, roster: Mapping[str, UnitTactics]):
        self.roster = roster

    def evaluate_batch(self, pairs):
        estimates = []
        for pair in pairs:
            a = self._strength(pair.a.units, pair.b.units)
            b = self._strength(pair.b.units, pair.a.units)
            chance = 1 / (1 + exp(-max(-40, min(40, (a - b) / 2.4))))
            estimates.append(CombatEstimate(backend=Backend.POSITION_PROXY, win_probability=chance))
        return estimates

    def _strength(self, board, enemy):
        opening = Opening(board, enemy, self.roster)
        positions = tuple(INDEX[cell] for cell in opening.own)
        if not positions:
            return 0.
        score = opening.score(positions)
        threats = opening.field(positions, full=False)
        value = 0.
        for cell, unit in zip(positions, opening.roles, strict=True):
            distance = min((DIST[cell][target] for target, _ in opening.enemies), default=0)
            delay = max(0, distance - unit.reach)
            disruption = min(.8, threats.airborne[cell] * .35 + threats.dive[cell] * .13)
            value += unit.power * (1 - disruption) * (1.6 - .12 * min(6, delay))
        return value + .6 * score


@dataclass(frozen=True, slots=True)
class PositioningResult:
    board: dict[str, UnitSnapshot]
    direction: str
    weights: tuple[float, ...]
    probability: float
    matrix: tuple[tuple[float, ...], ...]
    backend: Backend


def _direction(before, after, roster):
    def center(layout):
        targets = [(int(cell[-1]), roster.get(unit.apiName)) for cell, unit in layout.items()]
        carries = [col for col, role in targets if role and role.role == "carry"]
        cells = carries or [col for col, _ in targets]
        return sum(cells) / len(cells)
    delta = center(after) - center(before)
    if delta > .15:
        return "right"
    if delta < -.15:
        return "left"
    return "hold" if before == after else "adjust"


class PositioningPlanner:
    def __init__(self, roster, evaluator=None, backend=Backend.TICK):
        self.roster = dict(roster)
        self.evaluator, self.backend = evaluator, backend
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="positioning") if evaluator else None
        self._pending = set()

    def close(self):
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def solve(self, own, enemy, *, finals=False, limit_s=.145, draw=None):
        if not own.units or not enemy.units:
            raise ValueError("positioning requires two nonempty boards")
        if own.set_number != enemy.set_number:
            raise ValueError("positioning boards must share a season")
        if draw is not None and not 0 <= draw < 1:
            raise ValueError("mixing draw must be in [0, 1)")
        start = perf_counter()
        roster = self.roster.copy()
        for board in (own.units, enemy.units):
            for cell, unit in board.items():
                if unit.apiName not in roster:
                    roster[unit.apiName] = default_tactics(cell)
        formations = shortlist(own.units, enemy.units, roster)
        boards = [formation.board for formation in formations]
        if finals and own.units not in boards:
            boards.append(own.units)
        variants = opponent_variants(enemy.units) if finals else (enemy.units,)
        opponents = [enemy.model_copy(update={"units": variant}) for variant in variants]
        batches = [tuple(CombatPair(a=own.model_copy(update={"units": board}), b=opponent)
                         for opponent in opponents) for board in boards]
        backend = Backend.POSITION_PROXY
        matrix = None
        self._pending = {future for future in self._pending if not future.done()}
        if self._pool and not self._pending:
            futures = [self._pool.submit(self.evaluator.evaluate_batch, self.backend, batch) for batch in batches]
            _, pending = wait(futures, timeout=max(0, start + limit_s - .035 - perf_counter()))
            for future in pending:
                future.cancel()
            self._pending = {future for future in pending if not future.cancelled()}
            if not pending:
                try:
                    matrix = tuple(tuple(estimate.win_probability for estimate in future.result()) for future in futures)
                    backend = self.backend
                except (ValueError, KeyError, RuntimeError):
                    matrix = None
        if matrix is None:
            proxy = CombatEvaluator({Backend.POSITION_PROXY: OpeningProxy(roster)})
            estimates = iter(proxy.evaluate_batch(Backend.POSITION_PROXY,
                                                      tuple(pair for batch in batches for pair in batch)))
            matrix = tuple(tuple(next(estimates).win_probability for _ in batch) for batch in batches)
        if finals:
            weights, value = maximin(matrix)
            selected = max(range(len(boards)), key=lambda i: (weights[i], min(matrix[i])))
            if draw is not None:
                cumulative = 0.
                for index, weight in enumerate(weights):
                    cumulative += weight
                    if draw < cumulative:
                        selected = index
                        break
        else:
            selected = max(range(len(boards)), key=lambda i: matrix[i][0])
            weights = tuple(float(i == selected) for i in range(len(boards)))
            value = matrix[selected][0]
        board = boards[selected]
        return PositioningResult(board, _direction(own.units, board, roster), weights, value, matrix, backend)
