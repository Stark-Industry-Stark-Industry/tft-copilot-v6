"""Independent Bradley–Terry strength model using shared single-unit DPS."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import exp, isfinite, log1p

from core.dsl.dps import TargetDefense, UnitDps, marginal_dps, single_unit_dps

from .evaluator import Backend, CombatBoard, CombatEstimate, CombatPair


@dataclass(frozen=True, slots=True)
class Fighter:
    tier: int
    hp: float
    dps: UnitDps

    def __post_init__(self) -> None:
        if type(self.tier) is not int or not 1 <= self.tier <= 5:
            raise ValueError("shared-pool tier must be in 1..5")
        if not isfinite(self.hp) or self.hp <= 0:
            raise ValueError("fighter HP must be positive and finite")


@dataclass(frozen=True, slots=True)
class Equipment:
    bonus_ad: float = 0.0
    bonus_attack_speed: float = 0.0
    bonus_hp: float = 0.0
    bonus_ap: float = 0.0
    damage_amp: float = 0.0
    crit_chance: float = 0.0


@dataclass(frozen=True, slots=True)
class StrengthFeatures:
    log_hp: float
    log_dps: float
    level: float
    tier_sum: float

    def values(self) -> tuple[float, ...]:
        return (self.log_hp, self.log_dps, self.level, self.tier_sum)


class BradleyTerry:
    def __init__(self, set_number: int, roster: Mapping[str, Fighter], equipment: Mapping[str, Equipment] | None = None,
                 weights: StrengthFeatures = StrengthFeatures(0.6, 0.8, 0.08, 0.035)):
        self.set_number = set_number
        self.roster = dict(roster)
        self.equipment = dict(equipment or {})
        self.weights = weights
        self._stats = lru_cache(maxsize=4096)(self._unit_stats)

    def _unit_stats(self, api_name: str, stars: int, items: tuple[str, ...]) -> tuple[float, float, int]:
        base = self.roster[api_name]
        star_scale = (1.0, 1.8, 3.24, 5.832)[stars - 1]
        unit = replace(base.dps, base_ad=base.dps.base_ad * star_scale,
                       spell_damage=base.dps.spell_damage * star_scale)
        hp = base.hp * star_scale
        target = TargetDefense(armor=40, magic_resist=40)
        auto_and_spell = single_unit_dps(unit, target)
        if items:
            modifiers = [self.equipment[item] for item in items]
            upgraded = replace(unit, bonus_ad=unit.bonus_ad + sum(item.bonus_ad for item in modifiers),
                               bonus_attack_speed=unit.bonus_attack_speed + sum(item.bonus_attack_speed for item in modifiers),
                               spell_ap_scale=unit.spell_ap_scale + sum(item.bonus_ap for item in modifiers),
                               damage_amp=unit.damage_amp + sum(item.damage_amp for item in modifiers),
                               crit_chance=unit.crit_chance + sum(item.crit_chance for item in modifiers))
            auto_and_spell += marginal_dps(unit, upgraded, target)
            hp += sum(item.bonus_hp for item in modifiers)
        return hp, auto_and_spell, base.tier

    def features(self, board: CombatBoard) -> StrengthFeatures:
        if board.set_number != self.set_number:
            raise ValueError(f"Bradley–Terry catalog requires Set {self.set_number}")
        hp = dps = tier_sum = 0.0
        for unit in board.units.values():
            unit_hp, unit_dps, unit_tier = self._stats(unit.apiName, unit.stars, unit.items)
            hp += unit_hp
            dps += unit_dps
            tier_sum += unit_tier
        return StrengthFeatures(log1p(hp / 100), log1p(dps / 10), board.level, tier_sum)

    def _score(self, features: StrengthFeatures) -> float:
        return sum(weight * value for weight, value in zip(self.weights.values(), features.values(), strict=True))

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            return 1.0 / (1.0 + exp(-value))
        positive = exp(value)
        return positive / (1.0 + positive)

    def probability_from_features(self, a: StrengthFeatures, b: StrengthFeatures) -> float:
        return self._sigmoid(self._score(a) - self._score(b))

    def fit(self, examples: Sequence[tuple[StrengthFeatures, StrengthFeatures, bool]], *,
            epochs: int = 200, learning_rate: float = 0.05, regularization: float = 0.002) -> None:
        if not examples or epochs < 1 or not isfinite(learning_rate) or learning_rate <= 0 or regularization < 0:
            raise ValueError("invalid Bradley–Terry training settings")
        differences = [(tuple(x - y for x, y in zip(a.values(), b.values(), strict=True)), won)
                       for a, b, won in examples]
        weights = list(self.weights.values())
        for _ in range(epochs):
            gradients = [0.0] * len(weights)
            for difference, won in differences:
                error = self._sigmoid(sum(w * x for w, x in zip(weights, difference, strict=True))) - won
                for index, value in enumerate(difference):
                    gradients[index] += error * value
            for index, gradient in enumerate(gradients):
                weights[index] -= learning_rate * (gradient / len(differences) + regularization * weights[index])
        self.weights = StrengthFeatures(*weights)

    def evaluate_batch(self, pairs: Sequence[CombatPair]) -> tuple[CombatEstimate, ...]:
        return tuple(CombatEstimate(backend=Backend.BRADLEY_TERRY,
                                   win_probability=self.probability_from_features(self.features(pair.a),
                                                                                 self.features(pair.b)))
                     for pair in pairs)
