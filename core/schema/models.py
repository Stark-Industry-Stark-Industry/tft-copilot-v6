from enum import StrEnum
from math import isclose
from typing import Annotated, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


ApiName: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.][A-Za-z0-9_.+/:\-]*$")]
PlayerId: TypeAlias = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
# The canonical wire key is "row,col", with zero-based 4 × 7 board coordinates.
HexCoord: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[0-3],[0-6]$")]
StageRound: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*-[1-9][0-9]*$")]
Counter: TypeAlias = Annotated[int, Field(ge=0, strict=True)]
Probability: TypeAlias = Annotated[float, Field(ge=0, le=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)


class FsmState(StrEnum):
    LOBBY = "LOBBY"
    LOADING = "LOADING"
    PREP_HOME = "PREP_HOME"
    PREP_SCOUTING = "PREP_SCOUTING"
    COMBAT_HOME = "COMBAT_HOME"
    CAROUSEL = "CAROUSEL"
    AUGMENT_PICK = "AUGMENT_PICK"
    GAME_OVER = "GAME_OVER"


class ItemSource(StrEnum):
    PVE_ORB = "PVE_ORB"
    CAROUSEL = "CAROUSEL"
    AUGMENT = "AUGMENT"
    ANVIL = "ANVIL"
    UNKNOWN = "UNKNOWN"


class ItemSnapshot(Contract):
    apiName: ApiName
    source: ItemSource = ItemSource.UNKNOWN


class Consumables(Contract):
    duplicator: Counter = 0
    lesser_duplicator: Counter = 0
    magnetic_remover: Counter = 0
    reforger: Counter = 0
    component_anvil: Counter = 0
    completed_anvil: Counter = 0


class UnitSnapshot(Contract):
    apiName: ApiName
    stars: Annotated[int, Field(ge=1, le=4, strict=True)] = 1
    items: Annotated[tuple[ApiName, ...], Field(max_length=3)] = ()


class OpponentSnapshot(Contract):
    state_epoch: Counter
    timestamp_ms: Counter
    board: dict[HexCoord, UnitSnapshot] = Field(default_factory=dict)
    hp: int | None = None
    level: Counter | None = None
    gold: Counter | None = None
    eliminated: bool = False


ShopSlots: TypeAlias = tuple[ApiName | None, ApiName | None, ApiName | None, ApiName | None, ApiName | None]
BenchSlots: TypeAlias = Annotated[tuple[UnitSnapshot | None, ...], Field(min_length=9, max_length=9)]
AugmentSlots: TypeAlias = tuple[ApiName | None, ApiName | None, ApiName | None]


class GameState(Contract):
    state_epoch: Counter
    timestamp_ms: Counter
    fsm_state: FsmState
    stage_round: StageRound | None = None
    prep_seconds_left: Counter | None = None
    prep_timer_observed_ms: Counter | None = None
    hp: int | None = None
    gold: Counter | None = None
    level: Counter | None = None
    xp: Counter | None = None
    streak: int | None = None
    shop: ShopSlots = (None, None, None, None, None)
    bench: BenchSlots = (None,) * 9
    board: dict[HexCoord, UnitSnapshot] = Field(default_factory=dict)
    item_bench: tuple[ItemSnapshot, ...] = ()
    consumables: Consumables = Field(default_factory=Consumables)
    augments: AugmentSlots = (None, None, None)
    offered_augments: AugmentSlots = (None, None, None)
    rival_board: dict[HexCoord, UnitSnapshot] | None = None
    combat_won: bool | None = None
    active_traits: dict[ApiName, Counter] = Field(default_factory=dict)
    eligible_opponents: tuple[PlayerId, ...] = ()
    alive_opponents: tuple[PlayerId, ...] | None = None
    scouted_opponent: PlayerId | None = None
    opponent_cache: dict[PlayerId, OpponentSnapshot] = Field(default_factory=dict)


class BeliefState(Contract):
    state_epoch: Counter
    next_opponent_probs: dict[PlayerId, Probability] = Field(default_factory=dict)
    item_bag_posterior: Annotated[tuple[Probability, ...], Field(min_length=8, max_length=8)]
    pool_remaining_dist: dict[ApiName, dict[Annotated[int, Field(ge=0)], Probability]] = Field(default_factory=dict)
    contested_hazard: dict[ApiName, Probability] = Field(default_factory=dict)
    cashout_mode: bool = False

    @model_validator(mode="after")
    def _normalized_distributions(self):
        distributions = [self.next_opponent_probs.values(), self.item_bag_posterior]
        distributions.extend(values.values() for values in self.pool_remaining_dist.values())
        for probabilities in distributions:
            if probabilities and not isclose(sum(probabilities), 1, abs_tol=1e-6):
                raise ValueError("nonempty belief distributions must sum to one")
        return self


class StrategyDirective(Contract):
    source_epoch: Counter
    primary_comp: tuple[ApiName, ...] = ()
    pivot_comp: tuple[ApiName, ...] = ()
    unit_priorities: tuple[ApiName, ...] = ()
    item_intents: dict[ApiName, tuple[ApiName, ...]] = Field(default_factory=dict)
    tempo_mode: str
    rationale_zh: tuple[str, str]


class AtomicAction(Contract):
    action: str
    text_zh: str
    hotkey: str | None = None
    target_api_name: ApiName | None = None


class ShopHighlight(StrEnum):
    NONE = "NONE"
    BUY = "BUY"
    PAIR_HOLD = "PAIR_HOLD"


class PivotStage(StrEnum):
    NONE = "NONE"
    PREPARE = "PREPARE"
    COMMIT_PIVOT = "COMMIT_PIVOT"


class ItemSlam(Contract):
    components: tuple[ApiName, ApiName]
    target: HexCoord


class ActionPlan(Contract):
    state_epoch: Counter
    atomic_next_action: AtomicAction | None = None
    guardrail_alerts: tuple[str, ...] = ()
    shop_highlights: Annotated[tuple[ShopHighlight, ...], Field(min_length=5, max_length=5)] = (
        ShopHighlight.NONE,
    ) * 5
    roll_floor_gold: Counter | None = None
    item_slams: tuple[ItemSlam, ...] = ()
    carousel_ranking: tuple[ApiName, ...] = ()
    target_board_layout: dict[HexCoord, UnitSnapshot] = Field(default_factory=dict)
    pivot_2pc_stage: PivotStage = PivotStage.NONE


class RenderCmd(ActionPlan):
    positioning_tip: str | None = None
    recommended_augment: ApiName | None = None
    strategy_tip: str | None = None
    pivot_keep: tuple[ApiName, ...] = ()
    rationale_zh: tuple[str, str] | None = None
