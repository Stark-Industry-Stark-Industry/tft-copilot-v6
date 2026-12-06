"""Set 18 ports for pinned TFT_GOAT PettingZoo, tick combat and CombatNet features."""
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from types import FunctionType

from core.combat import Backend, CombatBoard, CombatEstimate, CombatPair
from core.dsl.season import SeasonRules

from .combat_catalog import catalog_tier
from .combat_onnx import BOARD_CAPACITY


GOAT_COMMIT = "d5358e9402569f745bea81b61c5aed0500c57d66"
SET_NUMBER = 18
PATCH = "16.23"


def _bind(function, **globals_override):
    """Give pinned functions per-bridge dependencies without changing upstream globals."""
    bound = FunctionType(function.__code__, function.__globals__ | globals_override, function.__name__,
                         function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


class GoatNameMap:
    def __init__(self, champions: dict[str, dict], goat_ids: set[str]):
        self._zh_by_api = {}
        self._api_by_zh = defaultdict(list)
        for api, row in champions.items():
            if api not in goat_ids:
                raise ValueError(f"unmapped Set 18 champion {api}")
            zh_cn = row["zh_cn"]["name"]
            if not zh_cn:
                raise ValueError(f"missing Chinese champion name for {api}")
            self._zh_by_api[api] = zh_cn
            self._api_by_zh[zh_cn].append(api)

    def api_from_zh(self, name: str) -> str:
        matches = self._api_by_zh.get(name, ())
        if len(matches) != 1:
            raise ValueError(f"expected one Set 18 champion named {name!r}, found {len(matches)}")
        return matches[0]

    def zh_from_api(self, api_name: str) -> str:
        return self._zh_by_api[api_name]

    def goat_from_api(self, api_name: str) -> str:
        self.zh_from_api(api_name)
        return api_name

    def api_from_goat(self, goat_id: str) -> str:
        return self.goat_from_api(goat_id)

    def goat_from_zh(self, name: str) -> str:
        return self.goat_from_api(self.api_from_zh(name))

    def zh_from_goat(self, goat_id: str) -> str:
        return self.zh_from_api(self.api_from_goat(goat_id))


class GoatBridge:
    def __init__(self, rules_path: Path, catalog_path: Path, raw_en_path: Path):
        self.rules = SeasonRules.load(rules_path)
        self.catalog = json.loads(catalog_path.read_bytes())
        if (self.rules.set_number, self.rules.patch, self.catalog["set_number"]) != (SET_NUMBER, PATCH, SET_NUMBER):
            raise ValueError("TFT_GOAT requires the pinned Set 18 16.23 rules and bilingual catalog")

        from tft_goat.data import content
        from tft_goat.engine import simulate
        from tft_goat.engine.config import GRID_COLS, GRID_ROWS
        from tft_goat.env.encoding import Encoder

        raw = json.loads(raw_en_path.read_bytes())
        profiles = [row for row in raw["setData"] if row.get("mutator") == "TFTSet18" and row.get("number") == 18]
        if len(profiles) != 1:
            raise ValueError("raw CommunityDragon data requires exactly one TFTSet18 profile")
        parse_set = _bind(content.build_set_content, SET_MUTATOR="TFTSet18", SET_NUMBER=SET_NUMBER)
        parsed = parse_set(raw, patch=PATCH)
        champions = self.catalog["champions"]
        self.names = GoatNameMap(champions, parsed.champions.keys())
        self.content = parsed.model_copy(update={"champions": {api: parsed.champions[api] for api in champions}})
        self.tiers = {api: catalog_tier(row, SET_NUMBER) for api, row in champions.items()}
        self.encoder = Encoder(self.content)

        def positioned_team(board, team, content, trait_bonus=0):
            units = simulate._build_team(board, team, content, trait_bonus=trait_bonus)
            for unit, snapshot in zip(units, board, strict=True):
                position = getattr(snapshot, "position", None)
                if position is not None:
                    row, col = position
                    unit.pos = position if team == 0 else (GRID_ROWS - 1 - row, GRID_COLS - 1 - col)
            return units

        self.run_positioned_combat = _bind(simulate.run_combat, _build_team=positioned_team)

    def board_units(self, board: CombatBoard) -> list:
        from tft_goat.env.state import BoardUnit

        if board.set_number != SET_NUMBER:
            raise ValueError("TFT_GOAT accepts only Set 18 combat boards")
        result = []
        for cell, unit in sorted(board.units.items()):
            champion = self.names.goat_from_api(unit.apiName)
            if any(item not in self.content.items for item in unit.items):
                raise ValueError(f"unknown Set 18 equipment on {unit.apiName}")
            native = BoardUnit(champion, unit.stars, True, len(unit.items), tuple(unit.items))
            row, col = cell.split(",")
            native.position = (int(row), int(col))
            result.append(native)
        return result

    def make_env(self):
        from tft_goat.engine.resolver import EngineResolver
        from tft_goat.env import actions, rounds
        from tft_goat.env.shop import Pool
        from tft_goat.env.tft_env import TftEnv

        rules, tiers = self.rules, self.tiers

        class Set18Pool(Pool):
            def __init__(self, set_content):
                self._by_cost = {tier: [] for tier in rules.pool_copies}
                self._remaining = {}
                for api in set_content.champions:
                    tier = tiers[api]
                    self._by_cost[tier].append(api)
                    self._remaining[api] = rules.pool_copies[tier]

        def roll_shop(level, pool, rng):
            odds = rules.shop_odds[min(level, max(rules.shop_odds))]
            chosen_tiers = rng.choice(tuple(odds), size=rules.shop_slots, p=tuple(odds.values()))
            slots = []
            for tier in chosen_tiers:
                choices = [api for api in pool.champions_of_cost(int(tier)) if pool.remaining(api)]
                counts = [pool.remaining(api) for api in choices]
                slots.append(str(rng.choice(choices, p=[n / sum(counts) for n in counts])) if choices else None)
            return slots

        def stage_damage(round_index):
            return rules.stage_damage(rounds.stage_of(round_index))

        start_round = _bind(rounds.start_round, roll_shop=roll_shop, is_god_round=lambda _: False,
                            is_god_boon_round=lambda _: False)
        fight = _bind(rounds._fight, stage_base_damage=stage_damage)
        resolve = _bind(rounds.resolve_combat, _fight=fight, stage_base_damage=stage_damage)
        apply_action = _bind(actions.apply_action, roll_shop=roll_shop, REROLL_COST=rules.roll_gold)
        legal_mask = _bind(actions.legal_mask, REROLL_COST=rules.roll_gold)

        class Set18Env(TftEnv):
            reset = _bind(TftEnv.reset, Pool=Set18Pool, start_round=start_round, choose_lobby_gods=lambda _: ())
            step = _bind(TftEnv.step, apply_action=apply_action, legal_mask=legal_mask, resolve_combat=resolve,
                         start_round=start_round)

        return Set18Env(set_content=self.content, resolver=EngineResolver())


class GoatTickBackend:
    def __init__(self, bridge: GoatBridge, *, trials: int = 1, seed: int = 0):
        if trials < 1:
            raise ValueError("at least one tick simulation is required")
        self.bridge, self.trials, self.seed = bridge, trials, seed

    def evaluate_batch(self, pairs: Sequence[CombatPair]) -> tuple[CombatEstimate, ...]:
        import numpy as np

        results = []
        for pair in pairs:
            a, b = self.bridge.board_units(pair.a), self.bridge.board_units(pair.b)
            if not a and not b:
                probability = 0.5
            else:
                rng = np.random.default_rng(self.seed)
                wins = sum(self.bridge.run_positioned_combat(a, b, self.bridge.content, rng).winner == 0
                           for _ in range(self.trials))
                probability = wins / self.trials
            results.append(CombatEstimate(backend=Backend.TICK, win_probability=probability))
        return tuple(results)


class GoatCombatFeatures:
    """The pinned board feature contract, with a Set 18 vocabulary signature."""

    def __init__(self, bridge: GoatBridge):
        self.bridge = bridge
        self.n_champ = bridge.encoder.n_champ
        self.n_trait = bridge.encoder.n_trait
        vocabulary = (GOAT_COMMIT, SET_NUMBER, PATCH, bridge.encoder.champ_index, bridge.encoder.trait_index)
        self.signature = sha256(json.dumps(vocabulary, sort_keys=True).encode()).hexdigest()
        self._cached = lru_cache(maxsize=4096)(self._encode)

    def encode(self, board: CombatBoard) -> tuple:
        if board.set_number != SET_NUMBER:
            raise ValueError("the CombatNet vocabulary is scoped to Set 18")
        # CombatNet mean-pools the input slots. Only overflow requires sorting for a stable cutoff.
        units = board.units
        snapshots = units.values() if len(units) <= BOARD_CAPACITY else (units[cell] for cell in sorted(units))
        return self._cached(tuple((unit.apiName, unit.stars, unit.items) for unit in snapshots))

    def _encode(self, units: tuple) -> tuple:
        import numpy as np
        from tft_goat.env.traits import active_traits

        encoder = self.bridge.encoder
        for api, _, items in units:
            self.bridge.names.goat_from_api(api)
            if any(item not in self.bridge.content.items for item in items):
                raise ValueError(f"unknown Set 18 equipment on {api}")
        indices = np.zeros(BOARD_CAPACITY, dtype=np.int64)
        stars = np.zeros(BOARD_CAPACITY, dtype=np.float32)
        items = np.zeros(BOARD_CAPACITY, dtype=np.float32)
        for index, (api, star, equipped) in enumerate(units[:BOARD_CAPACITY]):
            indices[index], stars[index], items[index] = encoder.champ_index[api], star, len(equipped)
        traits = np.zeros(encoder.n_trait, dtype=np.float32)
        for name, tier in active_traits([api for api, _, _ in units], self.bridge.content).items():
            index = encoder.trait_index.get(name)
            if index is not None:
                traits[index] = tier
        for feature in (indices, stars, items, traits):
            feature.setflags(write=False)
        return indices, stars, items, traits
