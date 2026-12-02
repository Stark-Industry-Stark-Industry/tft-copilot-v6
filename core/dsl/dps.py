"""Pure single-target DPS primitives based on carsonhu/tftsimulator.

Reference 071a90a7b4097bcdf78f4e2133f2555a5c16dc49, stats.py and champion.py.
The steady-state mana cycle models periodic autos and quarter-second mana ticks.
"""

from dataclasses import dataclass, fields
from math import floor, isfinite, prod
from typing import Literal


DamageType = Literal["physical", "magical", "true"]


@dataclass(frozen=True, slots=True)
class UnitDps:
    base_ad: float
    base_attack_speed: float
    bonus_ad: float = 0.0
    bonus_attack_speed: float = 0.0
    crit_chance: float = 0.25
    crit_multiplier: float = 1.4
    spell_damage: float = 0.0
    spell_ap_scale: float = 1.0
    spell_damage_type: DamageType = "magical"
    spell_can_crit: bool = False
    mana_cost: float = 0.0
    mana_on_attack: float = 0.0
    mana_per_second: float = 0.0
    mana_gain_multiplier: float = 1.0
    cast_seconds: float = 0.0
    mana_lock_seconds: float = 0.0
    armor_pierce: float = 0.0
    magic_pierce: float = 0.0
    damage_amp: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (int, float)) and not isfinite(value):
                raise ValueError(f"{field.name} must be finite")
        if self.base_ad < 0 or self.base_attack_speed <= 0 or min(
            self.mana_cost, self.mana_on_attack, self.mana_per_second,
            self.mana_gain_multiplier, self.cast_seconds, self.mana_lock_seconds,
        ) < 0:
            raise ValueError("invalid damage, attack speed or mana input")
        if self.spell_damage_type not in ("physical", "magical", "true"):
            raise ValueError("invalid spell damage type")


@dataclass(frozen=True, slots=True)
class TargetDefense:
    armor: float = 0
    magic_resist: float = 0
    armor_shred: float = 0
    magic_shred: float = 0


def _damage_multiplier(resist: float, *reductions: float) -> float:
    effective = max(0, resist) * prod(1.0 - min(1.0, max(0.0, value)) for value in reductions)
    return 100.0 / (100.0 + effective)


def _crit_multiplier(chance: float, crit_damage: float) -> float:
    chance = max(0.0, chance)
    overflow = max(0.0, chance - 1.0) / 2.0
    return 1.0 + min(1.0, chance) * (crit_damage + overflow - 1.0)


def _mana_cycle(unit: UnitDps, speed: float) -> tuple[float, int] | None:
    attack_gain = unit.mana_on_attack * unit.mana_gain_multiplier
    tick_gain = unit.mana_per_second * unit.mana_gain_multiplier / 4.0
    rate = attack_gain * speed + 4 * tick_gain
    if unit.mana_cost <= 0 or rate == 0:
        return None
    # Round the fill time up to the first qualifying attack or regeneration tick.
    low = 0.0
    high = (unit.mana_cost + attack_gain + tick_gain) / rate
    for _ in range(42):
        middle = (low + high) / 2
        mana = floor(middle * speed + 1e-10) * attack_gain + floor(middle * 4 + 1e-10) * tick_gain
        if mana >= unit.mana_cost:
            high = middle
        else:
            low = middle
    blocked = max(unit.cast_seconds, unit.mana_lock_seconds)
    autos = floor(high * speed + 1e-10) + floor(max(0.0, blocked - unit.cast_seconds) * speed)
    return high + blocked, autos


def single_unit_dps(unit: UnitDps, target: TargetDefense = TargetDefense()) -> float:
    speed = min(5.0, max(0.0, unit.base_attack_speed * (1.0 + unit.bonus_attack_speed)))
    crit = _crit_multiplier(unit.crit_chance, unit.crit_multiplier)
    physical = _damage_multiplier(target.armor, target.armor_shred, unit.armor_pierce)
    magical = _damage_multiplier(target.magic_resist, target.magic_shred, unit.magic_pierce)
    auto = unit.base_ad * max(0.0, 1.0 + unit.bonus_ad) * crit * physical
    cycle = _mana_cycle(unit, speed)
    amplification = max(0.0, 1.0 + unit.damage_amp)
    if cycle is None or unit.spell_damage <= 0:
        return auto * speed * amplification
    seconds, attacks = cycle
    mitigation = {"physical": physical, "magical": magical, "true": 1.0}[unit.spell_damage_type]
    spell = unit.spell_damage * unit.spell_ap_scale * mitigation * (crit if unit.spell_can_crit else 1.0)
    return amplification * (auto * attacks + spell) / seconds


def marginal_dps(before: UnitDps, after: UnitDps, target: TargetDefense = TargetDefense()) -> float:
    return single_unit_dps(after, target) - single_unit_dps(before, target)
