"""Bind live catalog identities and season probabilities to the platform-neutral planner."""
from collections import Counter
from core.belief import ComponentBag, MatchPool, contested_hazard
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import json

from adapters.tft_pc.combat_catalog import catalog_tier, load_symbolic_backend
from adapters.tft_pc.live_strategy import strategic_request
from adapters.tft_pc.strategy_transport import StrategyTransport
from core.planner.strategy_llm import StrategyCalls
from core.combat.evaluator import Backend, CombatEvaluator
from core.combat.positioning import UnitTactics
from core.planner.positioning import PositioningPlanner
from core.planner.scouting import ScoutPositioning
from core.dsl.dps import marginal_dps
from core.dsl.season import SeasonRules
from core.interface.guardrails import preparation_guardrails
from core.planner import decide, equipment_pairs
from core.schema.models import FsmState, GameState, ItemSlam, RenderCmd, StrategyDirective
from dataclasses import replace


@dataclass
class LiveDecisionEngine:
    catalog_path: Path
    rules_path: Path | None = None
    position_profiles: Path | None = None
    goat_source: Path | None = None
    goat_raw: Path | None = None
    strategy_data: Path | None = None
    llm_endpoint: str | None = None
    llm_model: str | None = None

    @cached_property
    def catalog(self):
        return json.loads(self.catalog_path.read_bytes())

    @cached_property
    def rules(self):
        if self.rules_path is None:
            return None
        rules = SeasonRules.load(self.rules_path)
        if rules.set_number != self.catalog["set_number"]:
            raise ValueError("live catalog and shop rules use different sets")
        return rules

    @cached_property
    def symbolic(self):
        try:
            return load_symbolic_backend(self.catalog_path)
        except ValueError as error:
            if "contains no champion combat stats" not in str(error):
                raise
            return None

    @cached_property
    def matching(self):
        return MatchPool()

    @cached_property
    def positioning(self):
        champions = self.catalog["champions"]
        roster = {}
        for api, row in champions.items():
            stats = row.get("stats") or {}
            reach = int(stats.get("range") or 0)
            if reach:
                role = "carry" if reach >= 3 else "tank" if (stats.get("armor") or 0) >= 45 else "fighter"
                roster[api] = UnitTactics(role=role, reach=reach)
        if self.position_profiles:
            profile = json.loads(self.position_profiles.read_bytes())
            if profile["set_number"] != self.catalog["set_number"] or set(profile["units"]) - champions.keys():
                raise ValueError("positioning profiles must match the loaded champion catalog")
            roster.update({api: UnitTactics(**data) for api, data in profile["units"].items()})
        evaluator = None
        if self.goat_source is not None:
            from adapters.tft_pc.goat_bridge import GoatBridge, GoatTickBackend
            if self.catalog["set_number"] != 18 or self.rules_path is None or self.goat_raw is None:
                raise ValueError("GOAT positioning requires the Set 18 catalog, rules and raw Set 18 source")
            import sys
            sys.path.insert(0, str(self.goat_source))
            bridge = GoatBridge(self.rules_path, self.catalog_path, self.goat_raw)
            evaluator = CombatEvaluator({Backend.TICK: GoatTickBackend(bridge, trials=2)})
        return ScoutPositioning(PositioningPlanner(roster, evaluator), self.catalog["set_number"])

    @cached_property
    def strategist(self):
        transport = StrategyTransport(self.llm_endpoint, self.llm_model) if self.llm_endpoint and self.llm_model else None
        return StrategyCalls(transport)

    @cached_property
    def strategic_policy(self):
        if self.strategy_data is None:
            return {}
        document = json.loads(self.strategy_data.read_bytes())
        if document["set_number"] != self.catalog["set_number"]:
            raise ValueError("strategic policy has a different season")
        return document

    def _present_advice(self, cmd, advice):
        tip = None
        if advice.chosen_augment:
            row = self.catalog["augments"][advice.chosen_augment]
            name = (row.get("zh_cn") or {}).get("name") or advice.chosen_augment
            tip = f"推荐强化  {name}"
        elif advice.pivot_comp:
            tip = "转型建议已更新，先在备战席留牌"
        return cmd.model_copy(update={"recommended_augment": advice.chosen_augment, "rationale_zh": advice.rationale_zh,
                                      "pivot_keep": advice.keep if advice.pivot_comp else (), "strategy_tip": tip})

    def poll(self, state, base):
        response = self.strategist.poll(state.state_epoch)
        if response is None:
            return None
        self._advice = response
        return self._present_advice(base, response)

    def __call__(self, state: GameState) -> RenderCmd:
        if state.fsm_state in {FsmState.LOBBY, FsmState.GAME_OVER}:
            self.__dict__.pop("matching", None)
            if "positioning" in self.__dict__:
                self.positioning.clear()
            if "strategist" in self.__dict__:
                self.strategist.reset()
            self._advice = None
            return RenderCmd(state_epoch=state.state_epoch)
        visible = {player for player, snapshot in state.opponent_cache.items() if not snapshot.eliminated}
        alive = visible | set(state.eligible_opponents) if state.alive_opponents is None else set(state.alive_opponents)
        self.matching.observe({"SELF", *alive})
        next_pool = self.matching.probabilities("SELF", state.eligible_opponents or None)
        preview = self.positioning.advise(state, next_pool)
        if state.fsm_state == FsmState.PREP_SCOUTING:
            return RenderCmd(state_epoch=state.state_epoch, target_board_layout=preview.layout,
                             positioning_tip=preview.tip)
        if state.fsm_state == FsmState.COMBAT_HOME:
            probable = next(iter(next_pool), None)
            explanation = (f"下轮注意 {probable} 的站位。" if probable else "留意对手前排与主输出的位置。")
            command = RenderCmd(state_epoch=state.state_epoch,
                                rationale_zh=("战斗开始，观察主输出是否被优先攻击。", explanation),
                                target_board_layout=preview.layout, positioning_tip=preview.tip)
            previous = getattr(self, "_advice", None)
            return (command.model_copy(update={"rationale_zh": previous.rationale_zh,
                                              "pivot_keep": previous.keep if previous.pivot_comp else ()})
                    if previous else command)
        request = None
        if state.fsm_state in {FsmState.AUGMENT_PICK, FsmState.PREP_HOME}:
            request = strategic_request(state, self.catalog, self.rules, self.strategic_policy)
            if request is not None:
                self._advice = self.strategist.start(request)
        if state.fsm_state == FsmState.AUGMENT_PICK:
            command = RenderCmd(state_epoch=state.state_epoch)
            return self._present_advice(command, self._advice) if request is not None else command
        own = Counter(unit.apiName for unit in (*state.bench, *state.board.values()) if unit and unit.stars == 1)
        targets = tuple(api for api, _ in own.most_common() if api in self.catalog["champions"])
        strategic = getattr(self, "_advice", None)
        strategy = StrategyDirective(source_epoch=state.state_epoch, unit_priorities=targets,
                                     primary_comp=strategic.primary_comp if strategic else (),
                                     pivot_comp=strategic.pivot_comp if strategic else (), tempo_mode="SYMBOLIC",
                                     rationale_zh=("优先完成现有对子。", "根据血量和金币决定搜牌深度。"))
        rules, probability = self.rules, 0.0
        if rules and targets and state.level:
            probability = self._slot_probability(state, own, targets[0], rules)
        plan = decide(state, strategy, p=probability, upgrade_owned=own[targets[0]] if targets else 0,
                      roll_cost=rules.roll_gold if rules else 2)
        if state.fsm_state in {FsmState.PREP_HOME, FsmState.CAROUSEL}:
            ranked, slams = self._equipment(state)
            alerts, action = preparation_guardrails(
                state, prices={api: row["cost"] for api, row in self.catalog["champions"].items()},
                priorities=targets, components=self.catalog["recipe_matrix"]["components"],
                board_confirmed=bool(state.board))
            plan = plan.model_copy(update={"carousel_ranking": ranked, "item_slams": slams,
                                          "atomic_next_action": action or plan.atomic_next_action,
                                          "guardrail_alerts": tuple(dict.fromkeys((*plan.guardrail_alerts, *alerts)))})
        command = RenderCmd(**(plan.model_dump() | {"target_board_layout": preview.layout}),
                            positioning_tip=preview.tip)
        return self._present_advice(command, strategic) if request is not None else command

    def _slot_probability(self, state, own, target, rules):
        champions = self.catalog["champions"]
        tier = catalog_tier(champions[target], rules.set_number)
        seen = Counter(own)
        for opponent in state.opponent_cache.values():
            if not opponent.eliminated:
                for unit in opponent.board.values():
                    seen[unit.apiName] += 3 ** (unit.stars - 1)
        copies = rules.pool_copies[tier]
        tier_roster = [api for api, row in champions.items() if catalog_tier(row, rules.set_number) == tier]
        remaining = sum(max(0, copies - seen[api]) for api in tier_roster)
        level = min(max(state.level, min(rules.shop_odds)), max(rules.shop_odds))
        rivals = [(op.gold, op.level) for op in state.opponent_cache.values() if not op.eliminated
                  and op.gold is not None and op.level is not None and any(unit.apiName == target for unit in op.board.values())]
        stage = int(state.stage_round.split("-")[0]) if state.stage_round else 2
        hazard = contested_hazard(rules, tier, rivals, stage)
        return rules.slot_probability(level, tier) * max(0, copies - seen[target]) / max(1, remaining) * (1 - hazard)

    def _equipment(self, state):
        if self.symbolic is None or not state.board:
            return (), ()
        matrix = self.catalog["recipe_matrix"]
        components = matrix["components"]
        inventory = tuple(item.apiName for item in state.item_bench if item.apiName in components)[:8]
        value, target = {}, {}
        for i, part_a in enumerate(components):
            for j in range(i, len(components)):
                recipe = matrix["items"][i][j]
                modifiers = self.symbolic.equipment.get(recipe)
                if modifiers is None:
                    continue
                pair = tuple(sorted((part_a, components[j])))
                candidates = []
                for cell, unit in state.board.items():
                    base = self.symbolic.roster.get(unit.apiName)
                    if base is None or len(unit.items) >= 3:
                        continue
                    dps = base.dps
                    augmented = replace(dps, bonus_ad=dps.bonus_ad + modifiers.bonus_ad,
                                        bonus_attack_speed=dps.bonus_attack_speed + modifiers.bonus_attack_speed,
                                        spell_ap_scale=dps.spell_ap_scale + modifiers.bonus_ap,
                                        damage_amp=dps.damage_amp + modifiers.damage_amp,
                                        crit_chance=dps.crit_chance + modifiers.crit_chance)
                    candidates.append((marginal_dps(dps, augmented) + modifiers.bonus_hp / 70, cell))
                if candidates:
                    value[pair], target[pair] = max(candidates)
        # In the absence of an orb event stream, only independently sourced inventory is evidence.
        stage = int(state.stage_round.split("-")[0]) if state.stage_round else 2
        bag = ComponentBag(tuple(components))
        bag.advance_pve_phase(max(1, stage - 1))
        for slot, item in enumerate(state.item_bench):
            bag.drop(str(slot), item)
        posterior = dict(zip(components, bag.posterior(), strict=True))
        _, pairs, ranking = equipment_pairs(inventory, value, posterior, hp=state.hp if state.hp is not None else 100, stage=stage,
                                            removers=state.consumables.magnetic_remover)
        capacity = Counter({cell: 3 - len(unit.items) for cell, unit in state.board.items()})
        slams = []
        for i, j in pairs:
            key = tuple(sorted((inventory[i], inventory[j])))
            cell = target[key]
            if capacity[cell] > 0:
                slams.append(ItemSlam(components=key, target=cell))
                capacity[cell] -= 1
        return ranking, tuple(slams)
