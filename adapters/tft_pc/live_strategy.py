"""Build strategic evidence from the PC catalog and observations."""
from core.belief import contested_hazard
from core.dsl.strategy import AugmentPayoff, AugmentValuation
from core.planner.strategy_llm import build_request


def _numeric(row, key, default):
    value = (row.get("stats") or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else default


def _unit_strength(unit, catalog):
    row = catalog[unit.apiName]
    return (row["cost"] + _numeric(row, "hp", 0) / 1000 + _numeric(row, "damage", 0) / 100) * unit.stars


def strategic_request(state, catalog, rules, policy):
    available = catalog["champions"]
    fielded = [unit for unit in state.board.values() if unit.apiName in available]
    reserve = [unit for unit in state.bench if unit and unit.apiName in available]
    primary = tuple(unit.apiName for unit in fielded)
    strengths = {id(unit): _unit_strength(unit, available) for unit in (*fielded, *reserve)}
    candidate = sorted((*fielded, *reserve), key=lambda unit: -strengths[id(unit)])[:len(fielded)]
    before = sum(strengths[id(unit)] for unit in fielded)
    gain = (sum(strengths[id(unit)] for unit in candidate) - before) / max(1, before)
    changed = len(set(unit.apiName for unit in candidate) - set(primary))
    pivot = tuple(unit.apiName for unit in candidate) if changed >= 2 else ()
    offers = [api for api in state.offered_augments if api]
    scores = {}
    for api in offers:
        payoffs = policy.get("augment_payoffs", {}).get(api)
        if payoffs is not None:
            scores[api] = AugmentValuation().score(tuple(AugmentPayoff.model_validate(row) for row in payoffs), horizon=6)
        else:
            variables = (catalog["augments"].get(api, {}).get("zh_cn") or {}).get("variables") or {}
            scores[api] = sum(float(value) for name, value in variables.items()
                              if name.casefold() in {"gold", "immediategold", "goldgranted"}
                              and isinstance(value, (int, float)))
    heat = {}
    for api in {*primary, *pivot}:
        rivals = [op for op in state.opponent_cache.values() if not op.eliminated and
                  any(unit.apiName == api for unit in op.board.values())]
        if rules is None:
            observations = [op for op in state.opponent_cache.values() if not op.eliminated and op.board]
            heat[api] = len(rivals) / max(1, len(observations))
        else:
            stage = int(state.stage_round.split("-")[0]) if state.stage_round else 2
            row = available[api]
            tier = row.get("tier", row.get("cost") if rules.set_number == 18 else None)
            if tier in rules.pool_copies:
                heat[api] = contested_hazard(rules, tier, [(op.gold, op.level) for op in rivals
                                                         if op.gold is not None and op.level is not None], stage)
    return build_request(state, catalog, offered=offers, scores=scores, heat=heat,
                         primary=primary, pivot=pivot, pivot_gain=gain)
