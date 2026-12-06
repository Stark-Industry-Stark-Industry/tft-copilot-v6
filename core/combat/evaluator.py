"""Platform-independent combat evaluation ports."""
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Protocol

from pydantic import Field, model_validator

from core.schema.models import Contract, GameState, HexCoord, OpponentSnapshot, Probability, UnitSnapshot


class Backend(StrEnum):
    COMBAT_NET = "A"
    TICK = "B"
    BRADLEY_TERRY = "C"
    POSITION_PROXY = "POSITION_PROXY"


class CombatBoard(Contract):
    set_number: Annotated[int, Field(gt=0, strict=True)]
    level: Annotated[int, Field(ge=1, le=15, strict=True)]
    units: dict[HexCoord, UnitSnapshot] = Field(default_factory=dict)

    @classmethod
    def from_snapshot(cls, snapshot: GameState | OpponentSnapshot, *, set_number: int) -> "CombatBoard":
        return cls(set_number=set_number, level=snapshot.level, units=snapshot.board)


class CombatPair(Contract):
    a: CombatBoard
    b: CombatBoard

    @model_validator(mode="after")
    def _same_set(self):
        if self.a.set_number != self.b.set_number:
            raise ValueError("combat boards must use the same set")
        return self


class CombatEstimate(Contract):
    backend: Backend
    win_probability: Probability
    expected_hp_loss: Annotated[float, Field(ge=0)] | None = None


class CombatBackend(Protocol):
    def evaluate_batch(self, pairs: Sequence[CombatPair]) -> Sequence[CombatEstimate]: ...


class CombatEvaluator:
    def __init__(self, backends: Mapping[Backend, CombatBackend]):
        self.backends = dict(backends)

    def evaluate(self, backend: Backend, pair: CombatPair) -> CombatEstimate:
        return self.evaluate_batch(backend, (pair,))[0]

    def evaluate_batch(self, backend: Backend, pairs: Sequence[CombatPair]) -> tuple[CombatEstimate, ...]:
        engine = self.backends[backend]
        if not pairs:
            return ()
        estimates = tuple(engine.evaluate_batch(pairs))
        if len(estimates) != len(pairs) or any(est.backend != backend for est in estimates):
            raise ValueError("combat backend returned a mismatched result batch")
        return estimates
