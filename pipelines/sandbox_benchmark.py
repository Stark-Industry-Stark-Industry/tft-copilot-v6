"""Run the planner in real Set 18 PettingZoo lobbies against two baseline policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev
from math import sqrt
import json
import sys

from adapters.tft_pc.goat_bridge import GoatBridge
from core.planner import decide
from core.schema.models import FsmState, GameState, UnitSnapshot

ROOT = Path(__file__).resolve().parents[1]
ENV = None


def _setup(source, cached_catalog):
    global ENV
    sys.path.insert(0, str(source))
    bridge = GoatBridge(ROOT / "core/dsl/rules/set18-16.23.json", cached_catalog / "communitydragon-reference.json",
                        cached_catalog / "sources/communitydragon/en_us.json")
    ENV = bridge.make_env()


def _match(seed):
    import numpy as np
    from tft_goat.env import actions
    from tft_goat.env.economy import XP_TO_LEVEL
    from tft_goat.env.rounds import stage_of

    env = ENV
    _, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed ^ 42)
    seat = seed % 8
    policy = {f"player_{i}": ("planner" if i == seat else "random" if (i - seat) % 2 else "rules")
              for i in range(8)}
    for step in range(5100):
        selections = {}
        for agent in env.agents:
            mask = info[agent]["action_mask"]
            p = env._state.players[agent]
            if policy[agent] == "random":
                picks = np.flatnonzero(mask)
                selections[agent] = int(rng.choice(picks))
                continue
            ordered = [actions.PICK_AUGMENT_START, *range(actions.FIELD_BENCH_START, actions.FIELD_BENCH_START + 9),
                       actions.EQUIP]
            if len(p.board) + len(p.bench) < p.board_cap:
                ordered += list(range(actions.BUY_SHOP_START, actions.BUY_SHOP_START + 5))
            round_index = env._state.round_index
            if policy[agent] == "planner" and round_index > 2:
                counts = {}
                for unit in p.all_units():
                    if unit.star == 1:
                        counts[unit.champion_api] = counts.get(unit.champion_api, 0) + 1
                content = env.set_content
                roles = {trait for unit in p.board for trait in content.champions[unit.champion_api].traits}

                def strength(api, star=1, items=0):
                    champion = content.champions[api]
                    stats = champion.stats
                    base = (stats.hp / 150 + stats.damage * stats.attack_speed / 8) if stats else 8
                    return (base + champion.cost * 1.4 + .6 * len(roles.intersection(champion.traits))) * (
                        1.75 ** (star - 1)) * (1 + .18 * items)

                candidate = max(counts, default=None, key=lambda api: (counts[api], strength(api)))
                weakest = min(enumerate(p.board), default=None,
                              key=lambda indexed: strength(indexed[1].champion_api, indexed[1].star, indexed[1].items))
                reserve = sorted(enumerate(p.bench),
                                 key=lambda ix: strength(ix[1].champion_api, ix[1].star, ix[1].items), reverse=True)
                if reserve:
                    ordered = [actions.PICK_AUGMENT_START, *(actions.FIELD_BENCH_START + i for i, _ in reserve),
                               actions.EQUIP, *range(actions.BUY_SHOP_START, actions.BUY_SHOP_START + 5)
                               ] if len(p.board) + len(p.bench) < p.board_cap else [
                                   actions.PICK_AUGMENT_START, *(actions.FIELD_BENCH_START + i for i, _ in reserve),
                                   actions.EQUIP]
                if weakest and reserve and len(p.board) == p.board_cap:
                    weak_i, weak = weakest
                    strong = reserve[0][1]
                    if strength(strong.champion_api, strong.star, strong.items) > 1.15 * strength(
                            weak.champion_api, weak.star, weak.items):
                        index = actions.BENCH_BOARD_START + weak_i
                        if index < actions.EQUIP:
                            ordered.insert(0, index)
                level_gap = XP_TO_LEVEL.get(p.level, p.gold + 4) - p.xp
                state = GameState(state_epoch=round_index, timestamp_ms=step, fsm_state=FsmState.PREP_HOME,
                                  gold=p.gold, hp=p.hp, level=p.level, xp=p.xp, shop=tuple(p.shop),
                                  stage_round=f"{stage_of(round_index)}-1", prep_seconds_left=30,
                                  bench=tuple([UnitSnapshot(apiName=u.champion_api, stars=u.star)
                                               for u in p.bench] + [None] * (9 - len(p.bench))))
                cp = .037 if candidate and counts[candidate] > 0 else 0
                plan = decide(state, p=cp, upgrade_owned=counts.get(candidate, 0), level_cost=max(4, level_gap))
                action = plan.atomic_next_action
                offers = sorted(((i, api) for i, api in enumerate(p.shop) if api),
                                key=lambda slot: (counts.get(slot[1], 0), strength(slot[1])), reverse=True)
                for i, api in offers:
                    if counts.get(api) == 2:
                        ordered.insert(0, actions.BUY_SHOP_START + i)
                if p.level < 9 and (p.gold >= 35 or (action and action.hotkey == "F" and
                                                     level_gap <= 8 and p.gold >= 16)):
                    ordered.append(actions.BUY_XP)
                if weakest and p.gold >= 15 and len(p.bench) < 6:
                    _, weak = weakest
                    for i, api in offers:
                        if strength(api) > 1.20 * strength(weak.champion_api, weak.star, weak.items):
                            if not any(unit.champion_api == api for unit in p.bench):
                                ordered.append(actions.BUY_SHOP_START + i)
                if action and action.hotkey == "D" and (p.hp <= 45 or p.level >= 8) and p.gold > (plan.roll_floor_gold or 0):
                    ordered.append(actions.REROLL)
            elif p.gold >= 35 and p.level < 9:
                ordered.append(actions.BUY_XP)
            if len(p.board) + len(p.bench) >= p.board_cap and p.gold >= 10:
                owned = {unit.champion_api for unit in p.all_units()}
                ordered.extend(actions.BUY_SHOP_START + i for i, api in enumerate(p.shop) if api in owned)
            selections[agent] = next((index for index in ordered if mask[index]), actions.PASS)
        _, _, _, _, info = env.step(selections)
        if not env.agents:
            return [(policy[agent], player.placement) for agent, player in env._state.players.items()]
    raise RuntimeError(f"sandbox did not terminate for seed {seed}")


def benchmark(games, workers, source, catalog, seed_start=0):
    if min(games, workers) < 1:
        raise ValueError("games and workers must be positive")
    with ProcessPoolExecutor(max_workers=workers, initializer=_setup, initargs=(source, catalog)) as executor:
        grouped = {"planner": [], "random": [], "rules": []}
        head_to_head = {"random": [], "rules": []}
        placement_gaps = {"random": [], "rules": []}
        for results in executor.map(_match, range(seed_start, seed_start + games)):
            ranks = dict(results)
            for baseline in placement_gaps:
                placement_gaps[baseline].append(mean(place for name, place in results if name == baseline)
                                                - ranks["planner"])
            for policy, place in results:
                grouped[policy].append(place)
                if policy != "planner":
                    head_to_head[policy].append(ranks["planner"] < place)
    def paired_summary(gaps):
        center = mean(gaps)
        interval = 1.96 * stdev(gaps) / sqrt(len(gaps)) if len(gaps) > 1 else None
        return {"mean_placement_gain": center,
                "approx_95_ci": [center - interval, center + interval] if interval is not None else None}

    return {"games": games, "seed_start": seed_start, "paired_vs": {
        baseline: paired_summary(gaps) for baseline, gaps in placement_gaps.items()
    }, "policies": {
        name: {"appearances": len(places), "avp": mean(places), "top_four": mean(p <= 4 for p in places),
               "win": mean(p == 1 for p in places),
               **({"planner_head_to_head": mean(head_to_head[name])} if name in head_to_head else {})}
        for name, places in grouped.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/step2-goat-source/src")
    parser.add_argument("--catalog", type=Path, default=ROOT / "runs/step1-set19")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.games, args.workers, args.source, args.catalog, args.seed_start)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
