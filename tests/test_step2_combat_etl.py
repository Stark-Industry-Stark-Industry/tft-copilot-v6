import json
from collections import Counter
from pathlib import Path
import sqlite3
from statistics import median, quantiles
import sys
from time import perf_counter_ns
from urllib.parse import urlsplit

import pytest

from adapters.tft_pc.combat_catalog import catalog_pool_copies, load_symbolic_backend
from adapters.tft_pc.combat_onnx import OnnxCombatNet, export_initial_combat_net
from adapters.tft_pc.goat_bridge import GoatBridge, GoatCombatFeatures, GoatTickBackend
from adapters.tft_pc.riot_etl import MatchStore, RiotRateLimiter, RiotRequests, collect_ranked_matches, make_riotwatcher
from core.combat import Backend, BradleyTerry, CombatBoard, CombatEvaluator, CombatPair, Equipment, Fighter
from core.dsl.dps import UnitDps
from core.dsl.season import SeasonRules
from core.schema.models import UnitSnapshot


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "step1-set19"
RULES = ROOT / "core" / "dsl" / "rules" / "set18-16.23.json"


@pytest.fixture(scope="module")
def bridge():
    source = ROOT / "runs" / "step2-goat-source" / "src"
    catalog = RUN / "communitydragon-reference.json"
    raw = RUN / "sources" / "communitydragon" / "en_us.json"
    if not source.is_dir() or not catalog.is_file() or not raw.is_file():
        pytest.skip("prepare the pinned TFT_GOAT source and real Set 18 Step 1 cache for integration tests")
    pytest.importorskip("numpy")
    pytest.importorskip("pettingzoo")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(source))
        yield GoatBridge(RULES, catalog, raw)


def board(set_number, api_name, *, level=3, stars=1, cell="3,3", items=()):
    return CombatBoard(set_number=set_number, level=level,
                       units={cell: UnitSnapshot(apiName=api_name, stars=stars, items=items)})


def test_season_pool_lookup_uses_tier_and_cannot_mix_catalogs():
    rules18 = SeasonRules.load(RULES)
    rules19 = rules18.model_copy(update={"set_number": 19})
    api = "DA_BaronNashor19"
    catalog = {"set_number": 19, "champions": {api: {"apiName": api, "tier": 5, "cost": 7}}}
    assert catalog_pool_copies(rules19, catalog, api) == rules19.pool_copies[5]
    assert rules19.slot_probability(8, tier=5) == rules19.shop_odds[8][5]
    with pytest.raises(ValueError):
        rules19.slot_probability(8, tier=7)
    with pytest.raises(ValueError, match="same set"):
        catalog_pool_copies(rules18, catalog, api)


def test_bradley_terry_compares_dps_in_a_paired_batch():
    dps = UnitDps(base_ad=50, base_attack_speed=0.75)
    model = BradleyTerry(19, {"DA_Test": Fighter(5, 700, dps)}, {"DA_TestItem": Equipment(bonus_ad=0.35)})
    a = board(19, "DA_Test", items=("DA_TestItem",))
    b = board(19, "DA_Test")
    fa, fb = model.features(a), model.features(b)
    assert fa.log_dps > fb.log_dps
    evaluator = CombatEvaluator({Backend.BRADLEY_TERRY: model})
    ab, ba, equal = evaluator.evaluate_batch(Backend.BRADLEY_TERRY,
                                           [CombatPair(a=a, b=b), CombatPair(a=b, b=a), CombatPair(a=a, b=a)])
    assert ab.win_probability > 0.5
    assert ab.win_probability + ba.win_probability == pytest.approx(1)
    assert equal.win_probability == 0.5
    assert evaluator.evaluate_batch(Backend.BRADLEY_TERRY, []) == ()
    model.fit([(fa, fb, True), (fb, fa, False)], epochs=30)
    assert model.probability_from_features(fa, fb) > ab.win_probability


def test_goat_real_eight_player_match_uses_set18_rules_and_tick(bridge):
    from pettingzoo import ParallelEnv
    from tft_goat.engine.resolver import EngineResolver
    from tft_goat.env.actions import BUY_SHOP_START, FIELD_BENCH_START, PASS, PICK_AUGMENT_START
    from tft_goat.env.tft_env import MAX_ROUNDS, TftEnv

    env = bridge.make_env()
    obs, info = env.reset(seed=18)
    assert isinstance(env, (TftEnv, ParallelEnv))
    assert isinstance(env.resolver, EngineResolver)
    assert len(obs) == len(env.agents) == 8
    assert env._state.lobby_gods == ()
    assert env.set_content.set_number == 18
    assert env.set_content.patch == "16.23"
    assert env._state.pool.total_remaining() == sum(bridge.rules.pool_copies[tier] for tier in bridge.tiers.values())
    assert all(tier == 1 for player in env._state.players.values() for name in player.shop
               if name is not None for tier in (bridge.tiers[name],))

    calls = Counter()
    upstream = env.resolver.resolve

    def counted(board_a, board_b, content, rng, *args, **kwargs):
        calls["all"] += 1
        calls["both_fielded"] += bool(board_a and board_b)
        return upstream(board_a, board_b, content, rng, *args, **kwargs)

    env.resolver.resolve = counted
    rewards = {}
    for steps in range(600):
        actions = {}
        for agent in env.agents:
            mask = info[agent]["action_mask"]
            player = env._state.players[agent]
            choices = [FIELD_BENCH_START, PICK_AUGMENT_START]
            if len(player.all_units()) < max(1, player.board_cap):
                choices.extend(range(BUY_SHOP_START, BUY_SHOP_START + 5))
            actions[agent] = next((choice for choice in choices if mask[choice]), PASS)
        _, change, terminated, truncated, info = env.step(actions)
        rewards.update({agent: change[agent] for agent, did_end in terminated.items() if did_end})
        assert not any(truncated.values())
        if not env.agents:
            break
    assert not env.agents
    assert env._state.round_index < MAX_ROUNDS
    assert len(rewards) == 8
    assert sorted(p.placement for p in env._state.players.values()) == list(range(1, 9))
    assert max(rewards.values()) == 1 and min(rewards.values()) == -1
    assert calls["both_fielded"] > 0
    assert not any(name == "tft_goat.agent" or name.startswith("tft_goat.agent.") for name in sys.modules)
    print(f"sandbox players=8 steps={steps + 1} round_index={env._state.round_index} "
          f"tick_calls={calls['all']} both_fielded={calls['both_fielded']}")


def test_goat_bilingual_mapping_position_and_no_active_season_ids(bridge):
    api = next(api for api in bridge.tiers if bridge.names._api_by_zh[bridge.names.zh_from_api(api)] == [api])
    name = bridge.names.zh_from_api(api)
    assert bridge.names.goat_from_zh(name) == api
    assert bridge.names.zh_from_goat(api) == name
    assert bridge.names.api_from_goat(api) == api
    a = board(18, api, stars=2, cell="2,6")
    assert bridge.board_units(a)[0].position == (2, 6)
    assert bridge.board_units(a)[0].star == 2
    b = CombatBoard(set_number=18, level=1)
    result = CombatEvaluator({Backend.TICK: GoatTickBackend(bridge)}).evaluate(Backend.TICK, CombatPair(a=a, b=b))
    assert result.win_probability == 1
    with pytest.raises(ValueError, match="only Set 18"):
        bridge.board_units(board(19, "DA_BaronNashor19"))
    with pytest.raises(KeyError):
        bridge.board_units(board(18, "DA_BaronNashor19"))
    with pytest.raises(ValueError, match="Set 18"):
        GoatBridge(RULES, RUN / "catalog.json", RUN / "sources/communitydragon/en_us.json")


def test_onnx_combatnet_end_to_end_batch_latency(bridge, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    features = GoatCombatFeatures(bridge)
    path = export_initial_combat_net(tmp_path / "initial-combatnet.onnx", features, seed=18)
    net = OnnxCombatNet(path, features)
    c = load_symbolic_backend(RUN / "communitydragon-reference.json")
    evaluator = CombatEvaluator({Backend.COMBAT_NET: net, Backend.TICK: GoatTickBackend(bridge),
                                 Backend.BRADLEY_TERRY: c})
    champions = [api for api in bridge.tiers if api in c.roster][:16]
    def full_board(order, stars):
        return CombatBoard(set_number=18, level=8, units={
            f"3,{index}" if index < 7 else "2,3": UnitSnapshot(apiName=api, stars=stars)
            for index, api in enumerate(order)
        })

    pairs = tuple(CombatPair(a=full_board(champions[i:i + 8], 1),
                             b=full_board(champions[i + 1:i + 9], 2))
                  for i in range(8))
    expected = evaluator.evaluate_batch(Backend.COMBAT_NET, pairs)
    assert len(pairs) == len(expected) == 8 and net.weights == "untrained"
    for pair, estimate in zip(pairs, expected, strict=True):
        assert estimate.win_probability == pytest.approx(evaluator.evaluate(Backend.COMBAT_NET, pair).win_probability)
    assert len(evaluator.evaluate_batch(Backend.BRADLEY_TERRY, pairs)) == 8
    for _ in range(40):
        evaluator.evaluate_batch(Backend.COMBAT_NET, pairs)
    timings = []
    for _ in range(240):
        start = perf_counter_ns()
        evaluator.evaluate_batch(Backend.COMBAT_NET, pairs)
        timings.append((perf_counter_ns() - start) / 1_000_000)
    p95 = quantiles(timings, n=100)[94]
    print(f"ONNX CPU batch=8 units_per_board=8 warmed=40 iterations=240 median={median(timings):.4f}ms p95={p95:.4f}ms")
    assert p95 < 0.5


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_rate_limiter_enforces_both_rolling_windows():
    fake = FakeClock()
    limiter = RiotRateLimiter(fake.clock, fake.sleep)
    starts = []
    for _ in range(121):
        limiter.acquire()
        starts.append(fake.now)
    assert starts[19:21] == [0, 1]
    assert starts[99:101] == [4, 120]
    assert starts[119:121] == [120, 121]
    assert all(sum(instant - period < start <= instant for start in starts) <= tokens
               for instant in set(starts) for tokens, period in limiter.windows)


def payload(match_id, queue=1100, version="Version 16.23.744.1234 (release)"):
    rounds = (26, 26, 24, 23, 22, 21, 18, 12)
    return {"metadata": {"match_id": match_id}, "info": {
        "queue_id": queue, "game_version": version,
        "participants": [{"puuid": f"p{ix}", "placement": ix + 1, "level": 9 - ix // 2, "last_round": turn,
                          "units": [{"character_id": "DA_BaronNashor19", "tier": 2, "itemNames": []}]}
                         for ix, turn in enumerate(rounds)]
    }}


def test_riotwatcher_http_retry_rank_fetch_filters_sqlite_and_bias_pairs(monkeypatch, tmp_path):
    requests = pytest.importorskip("requests")
    pytest.importorskip("riotwatcher")
    fake = FakeClock()
    attempts = []
    accepted = "KR_1"
    modes = {"KR_2": payload("KR_2", queue=1090), "KR_3": payload("KR_3", version="Version 16.230.1"),
             accepted: payload(accepted)}

    def http(_session, method, url, **kwargs):
        path = urlsplit(url).path
        attempts.append((path, fake.now))
        response = requests.Response()
        response.url, response.status_code = url, 200
        if "/tft/league/" in path:
            body = {"entries": [{"puuid": "A", "leaguePoints": 100}, {"puuid": "B", "leaguePoints": 30}]}
        elif "/by-puuid/" in path:
            body = list(modes)
        else:
            match_id = path.rsplit("/", 1)[-1]
            body = modes[match_id]
            if match_id == accepted and sum(item[0] == path for item in attempts) == 1:
                response.status_code = 429
                response.headers["Retry-After"] = "2"
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests.sessions.Session, "request", http)
    watcher = make_riotwatcher("local-test-token")
    with sqlite3.connect(tmp_path / "tft.sqlite") as db:
        store = MatchStore(db, "16.23")
        request = RiotRequests(RiotRateLimiter(fake.clock, fake.sleep))
        call = {"platform": "kr", "routing": "asia", "players": 2}
        assert collect_ranked_matches(watcher, store, request, **call) == 1
        accepted_attempts = [when for path, when in attempts if path.endswith(accepted)]
        assert accepted_attempts == [0, 2]
        assert sum(path.endswith("KR_2") for path, _ in attempts) == 1
        assert [path.split("/")[-1] for path, _ in attempts[:3]] == ["challenger", "grandmaster", "master"]
        assert not store.insert(accepted, modes[accepted])
        assert db.execute("SELECT COUNT(*) FROM participants").fetchone() == (8,)
        snapshot = db.execute("SELECT payload_json FROM match_snapshots").fetchone()[0]
        assert json.loads(snapshot)["participants"][0]["units"][0]["character_id"] == "DA_BaronNashor19"
        pairs = {(pair.puuid_a, pair.puuid_b): pair for pair in store.pairs()}
        assert ("p0", "p4") not in pairs and ("p0", "p3") in pairs
        assert pairs["p0", "p3"].level_a == 9 and pairs["p0", "p3"].level_b == 8
        assert all(abs(p.last_round_a - p.last_round_b) <= 3 and p.a_won for p in pairs.values())
        assert collect_ranked_matches(watcher, store, request, **call) == 0
        assert [when for path, when in attempts if path.endswith(accepted)] == [0, 2]
        assert list(MatchStore(db, "16.24").pairs()) == []
