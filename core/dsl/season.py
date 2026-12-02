from math import isclose
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


BASE_STAGE_DAMAGE = (0, 2, 6, 7, 10, 12, 17, 150)
Tier = Annotated[int, Field(ge=1, le=5)]


class SeasonRules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    patch: str
    set_number: Annotated[int, Field(gt=0)]
    pool_copies: dict[Tier, Annotated[int, Field(gt=0)]]
    shop_odds: dict[int, dict[Tier, Annotated[float, Field(ge=0, le=1)]]]
    base_stage_damage: tuple[int, ...] = BASE_STAGE_DAMAGE
    roll_gold: Annotated[int, Field(gt=0)] = 2
    shop_slots: Literal[5] = 5
    source: str
    source_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None

    @model_validator(mode="after")
    def _check_rules(self):
        if not self.pool_copies or not self.shop_odds:
            raise ValueError("pool copies and shop probabilities are required")
        for level, probabilities in self.shop_odds.items():
            if level < 1 or not isclose(sum(probabilities.values()), 1, abs_tol=1e-8):
                raise ValueError(f"level {level} probabilities must sum to one")
            if probabilities.keys() - self.pool_copies.keys():
                raise ValueError(f"level {level} references an undefined pool tier")
        if len(self.base_stage_damage) != 8 or any(damage < 0 for damage in self.base_stage_damage):
            raise ValueError("damage requires eight nonnegative values")
        return self

    @classmethod
    def load(cls, path: Path) -> "SeasonRules":
        return cls.model_validate_json(path.read_bytes())

    def stage_damage(self, stage: int) -> int:
        if type(stage) is not int or stage < 1:
            raise ValueError("stage must be a positive integer")
        return self.base_stage_damage[min(stage, len(self.base_stage_damage)) - 1]

    def slot_probability(self, level: int, tier: Tier) -> float:
        if tier not in self.pool_copies:
            raise ValueError(f"unknown pool tier {tier}")
        return self.shop_odds[level].get(tier, 0.0)
