"""Lobby-local state and exact finite-population belief updates."""
from collections import Counter, deque
from math import comb, exp
from collections.abc import Iterable, Mapping

from core.dsl.season import SeasonRules
from core.schema.models import BeliefState, GameState, ItemSnapshot, ItemSource


class MatchPool:
    def __init__(self):
        self.alive: frozenset[str] | None = None
        self.exempt: dict[str, deque[str]] = {}

    def observe(self, alive: Iterable[str]) -> None:
        current = frozenset(alive)
        if self.alive is not None and self.alive - current:
            self.exempt.clear()
        self.alive = current

    def fought(self, a: str, b: str) -> None:
        if self.alive is None or a == b or not {a, b} <= self.alive:
            raise ValueError("both opponents must be distinct live players")
        window = 4 if len(self.alive) >= 8 else 3 if len(self.alive) == 7 else 2 if len(self.alive) > 4 else 1
        for player, opponent in ((a, b), (b, a)):
            history = self.exempt.setdefault(player, deque(maxlen=window))
            if opponent in history:
                history.remove(opponent)
            history.append(opponent)

    def probabilities(self, me: str, swords: Iterable[str] | None = None) -> dict[str, float]:
        alive = (self.alive or frozenset()) - {me}
        eligible = alive & set(swords) if swords is not None else alive - set(self.exempt.get(me, ()))
        eligible = eligible or alive
        return {name: 1 / len(eligible) for name in sorted(eligible)}


class ComponentBag:
    def __init__(self, axes: tuple[str, ...], copies: int = 1):
        if len(set(axes)) != 8 or copies < 1:
            raise ValueError("the bag needs eight unique components")
        self.axes = axes
        self.copies = copies
        self.draws: Counter[str] = Counter()
        self.observed: set[str] = set()
        self.last_pve_phase = 1

    def advance_pve_phase(self, number: int) -> None:
        if number > self.last_pve_phase:
            self.copies += number - self.last_pve_phase
            self.last_pve_phase = number

    def drop(self, event_id: str, item: ItemSnapshot) -> None:
        if item.source != ItemSource.PVE_ORB or item.apiName not in self.axes or event_id in self.observed:
            return
        self.observed.add(event_id)
        self.draws[item.apiName] += 1

    def posterior(self) -> tuple[float, ...]:
        counts = [max(0, self.copies - self.draws[name]) for name in self.axes]
        total = sum(counts)
        return tuple(count / total if total else 1 / 8 for count in counts)


def hypergeometric(population: int, copies: int, draws: int) -> dict[int, float]:
    if not 0 <= copies <= population or not 0 <= draws <= population:
        raise ValueError("invalid finite population")
    denominator = comb(population, draws)
    return {n: comb(copies, n) * comb(population - copies, draws - n) / denominator
            for n in range(max(0, draws - population + copies), min(draws, copies) + 1)}


def remaining_copies(*, population: int, copies: int, hidden_draws: int) -> dict[int, float]:
    return {copies - taken: prob for taken, prob in hypergeometric(population, copies, hidden_draws).items()}


def contested_hazard(rules: SeasonRules, tier: int, rivals: Iterable[tuple[int, int]], stage: int) -> float:
    if tier not in rules.pool_copies:
        raise ValueError("invalid pool tier")
    intensity = 0.0
    for gold, level in rivals:
        odds = rules.shop_odds[min(max(level, min(rules.shop_odds)), max(rules.shop_odds))]
        intensity += min(gold, 70) / rules.roll_gold * odds.get(tier, 0) * min(1, max(0, stage - 2) / 4)
    return 1 - exp(-intensity / rules.pool_copies[tier])


def build_belief(state: GameState, *, player: str, matches: MatchPool, bag: ComponentBag,
                 pool: Mapping[str, tuple[int, int, int]], hazards: Mapping[str, float],
                 cashout: bool = False, swords: Iterable[str] | None = None) -> BeliefState:
    return BeliefState(state_epoch=state.state_epoch, next_opponent_probs=matches.probabilities(player, swords),
                       item_bag_posterior=bag.posterior(),
                       pool_remaining_dist={api: remaining_copies(population=n, copies=k, hidden_draws=d)
                                            for api, (n, k, d) in pool.items()},
                       contested_hazard=dict(hazards), cashout_mode=cashout)
