"""Convert the Step 1 static catalog to season-scoped symbolic combat inputs."""
import json
from pathlib import Path

from core.combat import BradleyTerry, Equipment, Fighter
from core.dsl.dps import UnitDps
from core.dsl.season import SeasonRules


def catalog_tier(row: dict, set_number: int) -> int:
    # The Set 18 CommunityDragon catalog predates the explicit tier field.
    tier = row.get("tier", row.get("cost") if set_number == 18 else None)
    if type(tier) is not int or not 1 <= tier <= 5:
        raise ValueError(f"invalid shared-pool tier for {row['apiName']}")
    return tier


def catalog_pool_copies(rules: SeasonRules, catalog: dict, api_name: str) -> int:
    if catalog["set_number"] != rules.set_number:
        raise ValueError("static catalog and shared-pool rules must use the same set")
    return rules.pool_copies[catalog_tier(catalog["champions"][api_name], rules.set_number)]


def load_symbolic_backend(path: Path) -> BradleyTerry:
    catalog = json.loads(path.read_bytes())
    set_number = catalog["set_number"]
    roster = {}
    for api_name, row in catalog["champions"].items():
        stats = row.get("stats", {})
        if not all(stats.get(field) is not None for field in ("damage", "attackSpeed", "hp")):
            continue
        variables = row["en_us"].get("variables", {})
        damage = next((variables[key] for key in ("MagicDamage", "Damage", "ModifiedDamage")
                       if isinstance(variables.get(key), (int, float))), 0.0)
        # Tooltip summary fields may omit effects or use season-specific formulas.
        mana = max(0.0, float(stats.get("mana") or 0)) if damage > 0 else 0.0
        dps = UnitDps(base_ad=stats["damage"], base_attack_speed=stats["attackSpeed"],
                      crit_chance=stats.get("critChance") or 0.25, crit_multiplier=stats.get("critMultiplier") or 1.4,
                      spell_damage=damage, mana_cost=mana, mana_on_attack=10 if mana else 0)
        roster[api_name] = Fighter(catalog_tier(row, set_number), stats["hp"], dps)

    if not roster:
        raise ValueError(f"Set {set_number} catalog contains no champion combat stats")

    equipment = {}
    for api_name, row in catalog["items"].items():
        values = row["en_us"].get("variables", {})
        equipment[api_name] = Equipment(
            bonus_ad=_effect(values, "AD") / 100, bonus_attack_speed=_effect(values, "AS") / 100,
            bonus_hp=_effect(values, "HP"), bonus_ap=_effect(values, "AP") / 100,
            damage_amp=_effect(values, "DamageAmp"), crit_chance=_effect(values, "CritChance") / 100,
        )
    return BradleyTerry(set_number, roster, equipment)


def _effect(values: dict, name: str) -> float:
    value = values.get(name)
    return float(value) if isinstance(value, (int, float)) else 0.0
