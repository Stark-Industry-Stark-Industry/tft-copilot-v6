"""Deterministic equipment matching and finite-horizon economy search."""
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from math import comb


class Macro(StrEnum):
    HOLD_ECON = "HOLD_ECON"
    LEVEL_PUSH = "LEVEL_PUSH"
    SLOW_ROLL = "SLOW_ROLL"
    ROLL_FLOOR = "ROLL_FLOOR"
    ALL_IN = "ALL_IN"


def _multiply(a, b):
    columns = tuple(zip(*b, strict=True))
    return tuple(tuple(sum(v * w for v, w in zip(row, col, strict=True)) for col in columns) for row in a)


@cache
def _transition(probability: float, rolls: int, slots: int):
    one = tuple(tuple(sum(comb(slots, hit) * probability ** hit * (1 - probability) ** (slots - hit)
                          for hit in range(slots + 1) if min(3, current + hit) == target)
                      for target in range(4)) for current in range(4))
    result = tuple(tuple(float(row == col) for col in range(4)) for row in range(4))
    while rolls:
        if rolls & 1:
            result = _multiply(result, one)
        rolls >>= 1
        if rolls:
            one = _multiply(one, one)
    return result


def upgrade_probability(probability: float, rolls: int, owned: int = 0, duplicators: int = 0, slots: int = 5) -> float:
    if not 0 <= probability <= 1 or min(rolls, owned, duplicators) < 0 or slots < 1:
        raise ValueError("invalid search distribution")
    return _transition(probability, rolls, slots)[min(3, owned + duplicators)][3]


@dataclass(frozen=True, slots=True)
class MacroChoice:
    action: Macro
    floor: int
    value: float


def expectimax(gold: int, hp: int, stage: int, p: float, *, owned: int = 0, duplicators: int = 0,
               level_cost: int = 16, roll_cost: int = 2, cashout: bool = False) -> MacroChoice:
    """Three decisions deep, with chance states for the four copy counts."""
    if gold < 0 or roll_cost < 1 or level_cost < 1 or not 0 <= p <= 1 or min(owned, duplicators) < 0:
        raise ValueError("invalid economy state")
    urgency = 1 + 4 * (1 - min(100, max(0, hp)) / 100) ** 2 + max(0, stage - 3) * .15

    @cache
    def choices(bank: int, count: int, leveled: bool, depth: int):
        values = []
        for action, floor in ((Macro.HOLD_ECON, bank), (Macro.LEVEL_PUSH, bank - level_cost),
                              (Macro.SLOW_ROLL, 50), (Macro.ROLL_FLOOR, 20), (Macro.ALL_IN, 0)):
            if floor < 0 or floor > bank or (action == Macro.LEVEL_PUSH and leveled):
                continue
            if cashout and action == Macro.ALL_IN and hp > 10:
                continue
            is_roll = action not in {Macro.LEVEL_PUSH, Macro.HOLD_ECON} and count < 3
            rolls = (bank - floor) // roll_cost if is_roll else 0
            spent = level_cost if action == Macro.LEVEL_PUSH else rolls * roll_cost
            remaining = bank - spent
            up = leveled or action == Macro.LEVEL_PUSH
            distribution = _transition(p, rolls, 5)[count]
            reward = (4.5 if up and not leveled else 0) - (2 if cashout and hp > 10 and action == Macro.LEVEL_PUSH else 0)
            reward += min(remaining // 10, 5) * 0.9 - spent * .065
            if count < 3:
                reward += distribution[3] * (9 * urgency)
            if depth > 1:
                income = 5 + min(remaining // 10, 5)
                reward += .74 * sum(chance * max(next_choice.value for next_choice in
                                               choices(remaining + income, copies, up, depth - 1))
                                    for copies, chance in enumerate(distribution) if chance)
            values.append(MacroChoice(action, remaining, reward))
        return tuple(values)

    return max(choices(gold, min(3, owned + duplicators), False, 3), key=lambda value: value.value)


def equipment_pairs(components: tuple[str, ...], values: dict[tuple[str, str], float],
                    posterior: dict[str, float], *, hp: int, stage: int, removers: int = 0):
    if len(components) > 16:
        raise ValueError("at most 16 components supported by the equipment solver")
    urgency = 1 + 2 * (1 - min(100, max(0, hp)) / 100) ** 2 + max(0, stage - 3) / 10
    option_scale = 0.65 / (1 + max(0, removers))

    def value(a, b):
        return values.get(tuple(sorted((a, b))), 0.0)

    options = [option_scale * sum(weight * max(0, value(a, b)) for b, weight in posterior.items()) for a in components]

    @cache
    def solve(mask):
        if not mask:
            return 0., ()
        first = (mask & -mask).bit_length() - 1
        rest = mask ^ (1 << first)
        score, pairs = solve(rest)
        best = (score + options[first], pairs)
        for second in range(first + 1, len(components)):
            if not rest & (1 << second):
                continue
            immediate = value(components[first], components[second])
            if immediate <= 0:
                continue
            score, pairs = solve(rest ^ (1 << second))
            candidate = score + urgency * immediate
            if candidate > best[0]:
                best = candidate, ((first, second), *pairs)
        return best

    full = (1 << len(components)) - 1
    value_now, pairs = solve(full)

    def marginal(item):
        standalone = option_scale * sum(weight * max(0, value(item, other)) for other, weight in posterior.items())
        equipped = (solve(full ^ (1 << i))[0] + urgency * value(item, component) - value_now
                    for i, component in enumerate(components) if value(item, component) > 0)
        return max(standalone, max(equipped, default=0))

    ranking = tuple(sorted(posterior, key=lambda item: (-marginal(item), item)))
    return value_now, pairs, ranking
