from pathlib import PurePosixPath
from typing import Literal

from core.dsl.season import SeasonRules

from .tooltip import resolve_tooltip, tooltip_values


ItemCategory = Literal["COMPONENT", "CRAFTABLE", "EMBLEM", "ARTIFACT", "RADIANT", "SUPPORT", "CONSUMABLE"]
BASE_COMPONENTS = (
    "BFSword", "RecurveBow", "NeedlesslyLargeRod", "TearOfTheGoddess", "ChainVest",
    "NegatronCloak", "GiantsBelt", "SparringGloves",
)


def item_category(row: dict) -> ItemCategory | None:
    api_name = row["apiName"].casefold()
    tags = {tag.casefold() for tag in row.get("tags") or ()}
    if row.get("isAugment"):
        return None
    if "component" in tags:
        return "COMPONENT"
    if "consumable" in tags or "consumable" in api_name:
        return "CONSUMABLE"
    if "emblem" in api_name or "{ebcd1bac}" in tags or row.get("associatedTraits"):
        return "EMBLEM"
    if "{44ace175}" in tags or "artifact" in api_name:
        return "ARTIFACT"
    if "{6ef5c598}" in tags or "radiant" in api_name:
        return "RADIANT"
    if "{27557a09}" in tags or "support" in api_name:
        return "SUPPORT"
    if row.get("composition") or "{7ea41d13}" in tags:
        return "CRAFTABLE"
    return None


def recipe_matrix(items: dict[str, dict]) -> tuple[list[str], list[list[str]]]:
    axes = []
    for suffix in BASE_COMPONENTS:
        priorities = ("DA_Component_" + suffix, "TFT_Item_" + suffix)
        match = next((key for key in priorities if key in items and items[key]["category"] == "COMPONENT"), None)
        if match is None:
            raise ValueError(f"missing base component {suffix}")
        axes.append(match)
    indexes = set(axes)
    recipes = {}
    for row in items.values():
        parts = row.get("composition", [])
        if row["category"] != "CRAFTABLE" or len(parts) != 2 or not set(parts) <= indexes:
            continue
        pair = tuple(sorted(parts))
        if pair in recipes:
            raise ValueError(f"ambiguous recipe {pair}: {recipes[pair]}, {row['apiName']}")
        recipes[pair] = row["apiName"]
    if len(recipes) != 36:
        raise ValueError(f"expected 36 unordered base recipes, got {len(recipes)}")
    return axes, [[recipes[tuple(sorted((left, right)))] for right in axes] for left in axes]


def _by_id(rows: list[dict]) -> dict[str, dict]:
    mapped = {}
    for row in rows:
        key = row["apiName"]
        old = mapped.get(key)
        if old is not None and old != row:
            raise ValueError(f"conflicting duplicate apiName {key}")
        mapped[key] = row
    return mapped


def _profile(raw: dict, set_number: int) -> dict:
    rows = [row for row in raw["setData"] if row["number"] == set_number and row["mutator"] == f"TFTSet{set_number}"]
    if len(rows) != 1:
        raise ValueError(f"expected one standard set profile for TFTSet{set_number}, found {len(rows)}")
    return rows[0]


def _localized(row: dict, group: str) -> dict:
    desc = row.get("desc") or ""
    fields = row.get("effects") or {}
    variants = []
    result = {"name": row.get("name") or None}
    if group == "champions":
        ability = row.get("ability") or {}
        result["ability_name"] = ability.get("name") or None
        desc, fields = ability.get("desc") or "", ability.get("variables") or []
    elif group == "traits":
        # Traits may give a distinct value at each breakpoint. Keep each evaluation.
        for effect in fields:
            variables = {**effect.get("variables", {}), "MinUnits": effect["minUnits"], "MaxUnits": effect["maxUnits"]}
            value, missing = resolve_tooltip(desc, variables)
            variants.append({"min_units": effect["minUnits"], "max_units": effect["maxUnits"],
                             "variables": variables, "description": value, "unresolved": list(missing)})
        fields = {}
    description, unresolved = resolve_tooltip(desc, fields)
    return {**result, "raw_description": desc, "description": description, "unresolved": list(unresolved),
            "variables": tooltip_values(fields), **({"tiers": variants} if variants else {})}


def _pair(group: str, first: dict, second: dict) -> dict:
    row = {"apiName": first["apiName"], "zh_cn": _localized(first, group), "en_us": _localized(second, group)}
    if group == "champions":
        row.update(cost=second["cost"], traits=second.get("traits") or [], stats=second.get("stats") or {})
        row["icon_paths"] = list(dict.fromkeys(filter(None, (second.get("squareIcon"), second.get("icon"), second.get("tileIcon")))))
    else:
        row["icon_paths"] = [second["icon"]] if second.get("icon") else []
    return row


def _unwanted_unit(row: dict) -> bool:
    key = row["apiName"].casefold()
    return any(token in key for token in ("targetdummy", "trainingdummy", "testdummy", "summon", "pve_", "_monster"))


def build_catalog(zh: dict, en: dict, set_number: int, roster: dict[str, int] | None = None) -> dict:
    profiles = [_profile(payload, set_number) for payload in (zh, en)]
    catalogs = {}
    audit = {"unpaired": {}, "excluded_units": {}, "unclassified_items": []}
    objects = [_by_id(payload["items"]) for payload in (zh, en)]
    for group in ("champions", "traits", "items", "augments"):
        if group in ("items", "augments"):
            mappings = [
                {key: index[key] for key in profile[group] if key in index}
                for profile, index in zip(profiles, objects, strict=True)
            ]
        else:
            mappings = [_by_id(profile[group]) for profile in profiles]
        first, second = mappings
        audit["unpaired"][group] = {"only_zh_cn": sorted(first.keys() - second.keys()),
                                    "only_en_us": sorted(second.keys() - first.keys())}
        paired = {}
        for api_name in sorted(first.keys() & second.keys()):
            left, right = first[api_name], second[api_name]
            category = None
            if group == "champions":
                cost = right.get("cost")
                if roster is not None:
                    if api_name not in roster:
                        audit["excluded_units"][api_name] = "not in official shop roster"
                        continue
                    if roster[api_name] != cost:
                        raise ValueError(f"official cost mismatch for {api_name}")
                if cost not in range(1, 7) or (roster is None and (_unwanted_unit(right) or not right.get("traits"))):
                    audit["excluded_units"][api_name] = "out-of-cost or non-shop unit"
                    continue
            elif group == "items":
                if right.get("isAugment") or api_name in profiles[1]["augments"]:
                    continue
                category = item_category(right)
                if not category:
                    audit["unclassified_items"].append(api_name)
                    continue
            row = _pair(group, left, right)
            if category is not None:
                row.update(category=category, composition=right.get("composition") or [])
            paired[api_name] = row
        catalogs[group] = paired
    if roster is not None and set(roster) != catalogs["champions"].keys():
        raise ValueError(f"official shop IDs absent from the bilingual catalog: {sorted(set(roster) - catalogs['champions'].keys())}")
    axes, cells = recipe_matrix(catalogs["items"])
    return {**catalogs, "set_number": set_number, "recipe_matrix": {"components": axes, "items": cells},
            "audit": audit}


def legacy_image_url(root: str, path: str) -> str:
    clean = PurePosixPath(path.lower().lstrip("/"))
    if clean.parts[:1] != ("assets",) or ".." in clean.parts:
        raise ValueError(f"invalid CDragon asset path {path!r}")
    return f"{root}/game/{clean.with_suffix('.png')}"


def extract_legacy_rules(map_data: dict, patch: str, set_number: int, *, source: str,
                         source_sha256: str) -> SeasonRules:
    """Decode a legacy map's standard shop table and same-size per-tier bags."""
    profile = map_data[f"Maps/Shipping/Map22/Sets/TFTSet{set_number}"]
    table = map_data[profile["DropRateTables"]["Shop"]]["mDropRatesByLevel"]
    bags = map_data[profile["ShopContentData"]]["TierBags"]
    pool = {}
    for tier, bag in enumerate(bags, 1):
        counts = {unit["Count"] for unit in bag["TierBagEntries"]}
        if len(counts) != 1:
            raise ValueError(f"shop tier {tier} does not have one uniform pool size")
        pool[tier] = counts.pop()
    rates = {}
    for level, row in enumerate(table, 1):
        values = row["{bcf1e6a6}"]
        if len(values) != len(bags):
            raise ValueError(f"level {level} shop probabilities and tier bags differ")
        rates[level] = {tier: round(value, 7) for tier, value in enumerate(values, 1)}
    return SeasonRules(patch=patch, set_number=set_number, pool_copies=pool, shop_odds=rates,
                       source=source, source_sha256=source_sha256)
