"""Deterministic in-match retrieval and deadline-aware optional strategy calls."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
import re
from threading import Lock, Thread
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from core.schema.models import ApiName, FsmState, GameState


AUGMENT_ROUNDS = frozenset(("2-1", "3-2", "4-2"))
MAX_CALLS = 5
DEADLINE_S = 3.
ShortSentence = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=110)]
Roster = Annotated[tuple[ApiName, ...], Field(max_length=12)]


class StrategicAdvice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chosen_augment: ApiName | None
    primary_comp: Roster
    pivot_comp: Roster
    keep: Roster
    rationale_zh: tuple[ShortSentence, ShortSentence]


@dataclass(frozen=True, slots=True)
class StrategyRequest:
    epoch: int
    stage: str
    kind: Literal["augment", "pivot"]
    context: dict
    champions: frozenset[str]
    offered: frozenset[str]
    fallback: StrategicAdvice


def _tooltip(row: Mapping) -> dict:
    locale = row.get("zh_cn") or {}
    return {"name": locale.get("name"), "original": locale.get("raw_description"),
            "resolved": locale.get("description"), "variables": locale.get("variables") or {},
            "unresolved": locale.get("unresolved") or []}


def build_request(state: GameState, catalog: Mapping, *, offered=(), scores=None, heat=None,
                  primary=(), pivot=(), pivot_gain=0.) -> StrategyRequest | None:
    if state.stage_round is None:
        return None
    all_champions = catalog["champions"]
    all_augments = catalog["augments"]
    offered = tuple(dict.fromkeys(offered))
    primary = tuple(dict.fromkeys(api for api in primary if api in all_champions))[:12]
    pivot = tuple(dict.fromkeys(api for api in pivot if api in all_champions))[:12]
    if (state.fsm_state == FsmState.AUGMENT_PICK and state.stage_round in AUGMENT_ROUNDS and len(offered) == 3
            and all(api in all_augments for api in offered)):
        kind = "augment"
    elif (state.fsm_state == FsmState.PREP_HOME and state.prep_seconds_left is not None
          and state.prep_seconds_left >= 12 and isfinite(pivot_gain) and pivot_gain >= .12 and pivot):
        kind, offered = "pivot", ()
    else:
        return None
    champions = tuple(dict.fromkeys((*primary, *pivot, *(unit.apiName for unit in state.board.values()),
                                     *(unit.apiName for unit in state.bench if unit))))[:24]
    champions = tuple(api for api in champions if api in all_champions)
    values = {api: float((scores or {}).get(api, 0)) for api in offered}
    if any(not isfinite(value) for value in values.values()):
        raise ValueError("augment scores must be finite")
    top = max(offered, key=values.get) if offered else None
    fallback = StrategicAdvice(chosen_augment=top, primary_comp=primary, pivot_comp=pivot,
                               keep=pivot or primary,
                               rationale_zh=("优先保留能立即补强的弈子。",
                                             "先攒齐转型牌，再比较两套阵容的强度。" if pivot else "把金币留给下一轮的关键提升。"))
    context = {
        "stage": state.stage_round, "kind": kind, "hp": state.hp, "gold": state.gold, "level": state.level,
        "champions": {api: {"tooltip": _tooltip(all_champions[api]), "stats": all_champions[api].get("stats"),
                            "traits": all_champions[api].get("traits"), "cost": all_champions[api].get("cost")}
                      for api in champions},
        "augments": {api: {"tooltip": _tooltip(all_augments[api]), "symbolic_value": values[api]} for api in offered},
        "contested_heat": {api: float((heat or {}).get(api, 0)) for api in champions},
        "symbolic": fallback.model_dump(mode="json"),
    }
    return StrategyRequest(state.state_epoch, state.stage_round, kind, context,
                           frozenset(champions), frozenset(offered), fallback)


def validate_advice(request: StrategyRequest, raw) -> StrategicAdvice:
    model = StrategicAdvice.model_validate_json(raw) if isinstance(raw, (str, bytes)) else StrategicAdvice.model_validate(raw)
    if not set(model.primary_comp + model.pivot_comp + model.keep) <= request.champions:
        raise ValueError("response includes a champion outside the request allowlist")
    if ((model.chosen_augment not in request.offered) if request.kind == "augment" else model.chosen_augment is not None):
        raise ValueError("response includes an invalid augment")
    ids = re.findall(r"\b(?:TFT[0-9]*_|Set[0-9]+_|DA_)[A-Za-z0-9_]+", " ".join(model.rationale_zh))
    if not set(ids) <= request.champions | request.offered:
        raise ValueError("response explanation references an unrecognized game ID")
    return model


@dataclass(slots=True)
class _Pending:
    request: StrategyRequest
    deadline: float
    final: StrategicAdvice | None = None
    finished_at: float | None = None


class StrategyCalls:
    def __init__(self, transport: Callable | None = None, *, clock=monotonic):
        self.transport, self.clock = transport, clock
        self._pending = None
        self._resolved = None
        self._seen = set()
        self._lock = Lock()
        self.calls = 0

    def reset(self):
        with self._lock:
            self._pending = None
            self._resolved = None
            self._seen.clear()
            self.calls = 0

    def start(self, request: StrategyRequest) -> StrategicAdvice:
        with self._lock:
            key = request.kind, request.stage
            signature = request.epoch, *key, request.offered
            if self._resolved and self._resolved[0] == signature:
                return self._resolved[1]
            if self.transport is None or key in self._seen or self.calls >= MAX_CALLS:
                return request.fallback
            if self._pending and self._pending.request.epoch == request.epoch:
                return request.fallback
            self._seen.add(key)
            self.calls += 1
            job = _Pending(request, self.clock() + DEADLINE_S)
            self._pending = job
            Thread(target=self._fetch, args=(job,), daemon=True, name="strategic-llm").start()
        return request.fallback

    def _fetch(self, job):
        request = job.request
        try:
            raw = self.transport(request.context, StrategicAdvice.model_json_schema(), DEADLINE_S)
            result = validate_advice(request, raw)
        except (OSError, TimeoutError, ValidationError, ValueError, RuntimeError, TypeError):
            result = request.fallback
        finished_at = self.clock()
        with self._lock:
            job.finished_at, job.final = finished_at, result

    def poll(self, epoch: int) -> StrategicAdvice | None:
        with self._lock:
            job = self._pending
            if job is None:
                return None
            if job.request.epoch != epoch:
                self._pending = None
                return None
            if job.finished_at is None and self.clock() < job.deadline:
                return None
            self._pending = None
            advice = job.final if job.finished_at is not None and job.finished_at < job.deadline else job.request.fallback
            request = job.request
            self._resolved = ((request.epoch, request.kind, request.stage, request.offered), advice)
            return advice
