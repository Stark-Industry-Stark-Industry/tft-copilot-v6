from dataclasses import replace
from itertools import combinations_with_replacement
from pathlib import Path

import pytest
from pydantic import ValidationError

from adapters.tft_pc.cdragon_catalog import BASE_COMPONENTS, _unwanted_unit, item_category, recipe_matrix
from adapters.tft_pc.cdragon_sync import build_current_catalog
from adapters.tft_pc.tooltip import resolve_tooltip
from core.dsl import (
    BASE_STAGE_DAMAGE, AugmentPayoff, AugmentValuation, LossStreakCashout, SeasonRules,
    TargetDefense, UnitDps, marginal_dps, single_unit_dps,
)
from core.schema import (
    ActionPlan, BeliefState, Consumables, FsmState, GameState, ItemSnapshot, ItemSource, RenderCmd,
    StrategyDirective, UnitSnapshot,
)


def test_schema_round_trip_and_fixed_slot_counts():
    state = GameState(
        state_epoch=12, timestamp_ms=4050, fsm_state=FsmState.PREP_HOME, stage_round="2-1",
        hp=89, gold=30, level=5, xp=2, streak=-3, prep_seconds_left=17,
        shop=("DA_19_Ahri", None, None, None, None), board={"3,6": UnitSnapshot(apiName="DA_19_Ahri")},
        item_bench=(ItemSnapshot(apiName="DA_Component_BFSword", source=ItemSource.PVE_ORB),),
        consumables=Consumables(duplicator=1, lesser_duplicator=2, reforger=1),
        augments=("DA_AllThatShimmers+", None, None), eligible_opponents=("other",),
        opponent_cache={"other": {"timestamp_ms": 3900, "state_epoch": 11, "board": {}, "hp": 98}},
    )
    assert GameState.model_validate_json(state.model_dump_json()) == state
    assert len(state.bench) == 9 and len(state.shop) == 5 and len(state.augments) == 3
    with pytest.raises(ValidationError):
        GameState(state_epoch=12, timestamp_ms=0, fsm_state="PREP_HOME", board={"4,0": {}})
    with pytest.raises(ValidationError):
        GameState(state_epoch=12, timestamp_ms=0, fsm_state="PREP_HOME", shop=("DA_19_Ahri",))
    with pytest.raises(ValidationError):
        Consumables(duplicator=-1)


def test_belief_and_render_contracts():
    belief = BeliefState(
        state_epoch=12, item_bag_posterior=(0.125,) * 8,
        pool_remaining_dist={"DA_19_Ahri": {2: 0.5, 3: 0.5}}, next_opponent_probs={"other": 1},
    )
    assert BeliefState.model_validate_json(belief.model_dump_json()) == belief
    with pytest.raises(ValidationError):
        BeliefState(state_epoch=12, item_bag_posterior=(0.5,) * 8)
    plan = ActionPlan(state_epoch=12, atomic_next_action={"action": "BUY", "text_zh": "购买阿狸", "hotkey": "E"})
    rendered = RenderCmd(**plan.model_dump(), rationale_zh=("先提升质量。", "保留经济选择。"))
    assert RenderCmd.model_validate_json(rendered.model_dump_json()) == rendered


@pytest.mark.parametrize(
    ("description", "variables", "expected"),
    [
        ("伤害 @ModifiedDamage@", [{"name": "ModifiedDamage", "value": [0, 110, 165, 250, 300, 0, 0]}],
         "伤害 110/165/250"),
        ("回复 @HealAmount*100@%", {"HealAmount": 0.350000001}, "回复 35%"),
        ("结果 @(HealAmount + Bonus) * 100@", {"healamount": 0.1, "Bonus": 0.25}, "结果 35"),
        ("回复 @HealAmount*100@%", {"{92b8dc84}": 0.25}, "回复 @HealAmount*100@%"),
    ],
)
def test_tooltip_formulas(description, variables, expected):
    assert resolve_tooltip(description, variables)[0] == expected


def test_tooltip_reports_unknown_and_does_not_run_calls():
    description = "@Missing@ / @sum([1,2])@ / @100/0@"
    assert resolve_tooltip(description, {}) == (description, ("Missing", "sum([1,2])", "100/0"))


def base_recipe_items():
    axes = ["DA_Component_" + suffix for suffix in BASE_COMPONENTS]
    items = {name: {"apiName": name, "category": "COMPONENT", "composition": []} for name in axes}
    for index, parts in enumerate(combinations_with_replacement(axes, 2)):
        name = f"DA_Recipe{index}"
        items[name] = {"apiName": name, "category": "CRAFTABLE", "composition": list(parts)}
    return axes, items


def test_recipe_matrix_is_complete_symmetric_and_checks_conflicts():
    expected, items = base_recipe_items()
    axes, cells = recipe_matrix(items)
    assert axes == expected and len(cells) == 8
    assert cells[0][0] == "DA_Recipe0" and cells[0][1] == cells[1][0] == "DA_Recipe1"
    assert len({value for row in cells for value in row}) == 36
    items["duplicate"] = {**items["DA_Recipe1"], "apiName": "duplicate"}
    with pytest.raises(ValueError, match="ambiguous"):
        recipe_matrix(items)


def test_active_export_preserves_legendary_shop_tier_and_asserts_set():
    _, items = base_recipe_items()
    groups = {
        "champions": {"DA_19_Unit": {"id": "DA_19_Unit", "name": "Unit", "tier": 5, "cost": 7}},
        "items": {key: {"id": key, "name": key} for key in items},
        "traits": {}, "augments": {}, "stage_rounds": {"Standard19": {"stages": {}}},
    }
    raw = {(locale, group): {"data": rows} for locale in ("zh_cn", "en_us") for group, rows in groups.items()}
    result = build_current_catalog(raw, {"items": items, "set_number": 18}, 19, "https://example.com")
    assert result["champions"]["DA_19_Unit"]["cost"] == 7
    assert result["champions"]["DA_19_Unit"]["tier"] == 5
    assert result["recipe_matrix"]["reference_set"] == 18
    with pytest.raises(ValueError, match="Standard20"):
        build_current_catalog(raw, {"items": items, "set_number": 18}, 20, "https://example.com")
    assert _unwanted_unit({"apiName": "TFT_TargetDummy"})
    assert item_category({"apiName": "DA_RadiantItem", "tags": ["{6ef5c598}"]}) == "RADIANT"


def test_shipped_season_rules():
    root = Path(__file__).resolve().parents[1]
    rules = SeasonRules.load(root / "core" / "dsl" / "rules" / "set18-16.23.json")
    assert rules.pool_copies == {1: 30, 2: 25, 3: 18, 4: 10, 5: 9}
    assert rules.slot_probability(8, 4) == pytest.approx(0.30)
    assert rules.base_stage_damage == BASE_STAGE_DAMAGE
    assert rules.stage_damage(6) == 12 and rules.stage_damage(9) == 150


def test_cashout_override_is_epoch_bound():
    rule = LossStreakCashout(cashout_progress=40, emergency_hp=18)
    state = GameState(state_epoch=5, timestamp_ms=10, fsm_state="PREP_HOME", hp=30, streak=-3)
    directive = StrategyDirective(source_epoch=5, tempo_mode="HOLD", rationale_zh=("保护经济。", "继续观察。"))
    assert rule.override(state, directive, trait_active=True, progress=20).tempo_mode == "BUILD_CASHOUT"
    assert rule.override(state, directive, trait_active=True, progress=40).tempo_mode == "CASHOUT"
    assert rule.override(state, directive, trait_active=False, progress=50) == directive
    with pytest.raises(ValueError, match="epoch"):
        rule.override(state, directive.model_copy(update={"source_epoch": 4}), trait_active=True, progress=40)


def test_symbolic_augment_discount_and_horizon():
    model = AugmentValuation(round_discount=0.5, equipment_weight=2, trait_weight=3)
    payoffs = (
        AugmentPayoff(rounds_from_now=0, gold_equivalent=4, equipment_value=2),
        AugmentPayoff(rounds_from_now=2, probability=0.5, trait_value=8),
    )
    assert model.score(payoffs, horizon=1) == pytest.approx(8)
    assert model.score(payoffs, horizon=2) == pytest.approx(11)


def test_marginal_dps_attack_resist_crit_and_mana_cycle():
    unit = UnitDps(base_ad=100, base_attack_speed=1, crit_chance=0.5, crit_multiplier=1.4)
    target = TargetDefense(armor=100)
    assert single_unit_dps(unit, target) == pytest.approx(60)
    assert marginal_dps(unit, replace(unit, bonus_attack_speed=0.25), target) == pytest.approx(15)
    assert single_unit_dps(replace(unit, armor_pierce=0.5), target) == pytest.approx(80)
    caster = UnitDps(base_ad=20, base_attack_speed=1, crit_chance=0, spell_damage=100,
                     mana_cost=40, mana_on_attack=10, cast_seconds=1, mana_lock_seconds=1)
    assert single_unit_dps(caster) == pytest.approx((4 * 20 + 100) / 5)
