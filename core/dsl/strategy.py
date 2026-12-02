from math import fsum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from core.schema import GameState, StrategyDirective


class LossStreakCashout(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cashout_progress: Annotated[int, Field(gt=0)]
    emergency_hp: Annotated[int, Field(ge=1, le=100)]
    minimum_loss_streak: Annotated[int, Field(ge=1)] = 2

    def override(
        self, state: GameState, directive: StrategyDirective, *, trait_active: bool, progress: int,
    ) -> StrategyDirective:
        if progress < 0:
            raise ValueError("cashout progress cannot be negative")
        if state.state_epoch != directive.source_epoch:
            raise ValueError("directive is from a different state epoch")
        if not trait_active:
            return directive
        if progress >= self.cashout_progress or (
            state.hp is not None and 0 < state.hp <= self.emergency_hp
        ):
            mode, explanation = "CASHOUT", "收菜周期到达兑现目标或进入血量警戒，优先提高本轮胜率。"
        elif state.streak is not None and state.streak <= -self.minimum_loss_streak:
            mode, explanation = "BUILD_CASHOUT", "连败奖励仍在累积，保留可在后续兑现的资源。"
        else:
            return directive
        return directive.model_copy(update={
            "tempo_mode": mode, "rationale_zh": (directive.rationale_zh[0], explanation),
        })


class AugmentPayoff(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    rounds_from_now: Annotated[int, Field(ge=0)]
    probability: Annotated[float, Field(ge=0, le=1)] = 1.0
    gold_equivalent: float = 0
    equipment_value: float = 0
    trait_value: float = 0
    combat_value: float = 0


class AugmentValuation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    round_discount: Annotated[float, Field(gt=0, le=1)] = 0.9
    equipment_weight: Annotated[float, Field(ge=0)] = 1.0
    trait_weight: Annotated[float, Field(ge=0)] = 1.0
    combat_weight: Annotated[float, Field(ge=0)] = 1.0

    def score(self, payoffs: tuple[AugmentPayoff, ...], *, horizon: int) -> float:
        if horizon < 0:
            raise ValueError("round horizon cannot be negative")
        return fsum(
            payoff.probability * self.round_discount ** payoff.rounds_from_now * (
                payoff.gold_equivalent + self.equipment_weight * payoff.equipment_value
                + self.trait_weight * payoff.trait_value + self.combat_weight * payoff.combat_value
            )
            for payoff in payoffs if payoff.rounds_from_now <= horizon
        )
