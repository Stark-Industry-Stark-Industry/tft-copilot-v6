"""Evaluate deterministic PC decisions on refinery keyframes without network access."""
from adapters.tft_pc.decision_engine import LiveDecisionEngine
from adapters.tft_pc.live_strategy import strategic_request
from core.combat.positioning import shortlist
from core.combat import CombatBoard
from core.schema.models import GameState, UnitSnapshot


def with_predictions(rows, catalog, rules=None, policy=None):
    engine = LiveDecisionEngine(catalog, rules, strategy_data=policy)
    for row in rows:
        if row.get("predictions") or "state" not in row:
            yield row
            continue
        state = GameState.model_validate(row["state"])
        kind = row.get("kind")
        predictions = []
        if kind == "augment" and len(row.get("offered", ())) == 3:
            state = state.model_copy(update={"offered_augments": tuple(row["offered"])})
            request = strategic_request(state, engine.catalog, engine.rules, engine.strategic_policy)
            if request:
                predictions = sorted(request.context["augments"],
                                     key=lambda api: -request.context["augments"][api]["symbolic_value"])
        elif kind == "roll_floor":
            command = engine(state)
            if command.roll_floor_gold is not None:
                predictions = [command.roll_floor_gold]
        elif kind == "slam":
            _, slams = engine._equipment(state)
            predictions = [{"components": list(slam.components), "cell": slam.target} for slam in slams]
        elif kind == "positioning" and state.board and row.get("rival"):
            rival = {cell: UnitSnapshot.model_validate(unit) for cell, unit in row["rival"].items()}
            planner = engine.positioning.planner
            set_number = engine.catalog["set_number"]
            ours = CombatBoard(set_number=set_number, level=state.level or min(15, len(state.board)), units=state.board)
            other = CombatBoard(set_number=set_number, level=min(15, len(rival)), units=rival)
            prioritized = planner.solve(ours, other).board
            candidates = [prioritized, *(formation.board for formation in shortlist(state.board, rival, planner.roster)
                                         if formation.board != prioritized)]
            predictions = [{cell: unit.model_dump(mode="json") for cell, unit in candidate.items()}
                           for candidate in candidates[:3]]
        yield row | {"predictions": predictions}
