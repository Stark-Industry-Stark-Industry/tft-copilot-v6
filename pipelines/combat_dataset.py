"""Join refinery or HUD combat evidence and split it by independent game."""
from collections.abc import Iterable
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np

from core.schema.models import FsmState
from .video_refinery import valid_hp_loss


def records(path: Path):
    if path.suffix.lower() in {".sqlite", ".db", ".sqlite3"}:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            for (payload,) in connection.execute("SELECT payload FROM events ORDER BY id"):
                yield json.loads(payload)
    else:
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def hud_combat(items: Iterable[dict], *, source_name: str, passthrough=False):
    sessions = {}
    episodes = {}
    waiting = set()
    for record in items:
        if record.get("kind") == "combat":
            yield record
            continue
        if passthrough:
            yield record
        state = record.get("state")
        if not state:
            continue
        instance = record.get("session_id", source_name)
        phase = state.get("fsm_state")
        prior, fighting, ended, outcome = sessions.get(instance, (None, None, None, None))
        if phase in {FsmState.LOBBY, FsmState.LOADING}:
            if instance not in waiting and prior is not None:
                episodes[instance] = episodes.get(instance, 0) + 1
            waiting.add(instance)
            sessions.pop(instance, None)
            continue
        waiting.discard(instance)
        game = record.get("match_id") or f"{instance}:{episodes.get(instance, 0)}"
        timestamp = state.get("timestamp_ms")
        if timestamp is None:
            continue
        if phase == FsmState.COMBAT_HOME:
            if prior is None or prior["fsm_state"] != FsmState.COMBAT_HOME:
                fighting, ended, outcome = None, None, None
            if fighting is None and state.get("rival_board") and state.get("stage_round")                     and ((prior or state).get("hp") is not None):
                fighting = state | {"hp": (prior or state)["hp"], "set_number": record.get("set_number")}
            if fighting is not None and type(state.get("combat_won")) is bool:
                outcome = state["combat_won"]
        elif fighting is not None and phase in {FsmState.PREP_HOME, FsmState.GAME_OVER}:
            ended = timestamp if ended is None else ended
            if type(state.get("combat_won")) is bool:
                outcome = state["combat_won"]
            if timestamp - ended >= 1800 and state.get("hp") is not None and outcome is not None:
                before, after = fighting["hp"], state["hp"]
                stage_round = fighting["stage_round"]
                stage = int(stage_round.split("-")[0])
                enemy = len(fighting["rival_board"])
                if valid_hp_loss(stage, before, after, outcome, enemy):
                    yield {"kind": "combat", "match_id": game, "stage": stage, "stage_round": stage_round,
                           "actual_win": outcome, "actual_hp_loss": before - after,
                           "hp_before": before, "hp_after": after, "enemy_initial": enemy,
                           "board_a": fighting["board"], "board_b": fighting["rival_board"],
                           "set_number": fighting["set_number"], "level_a": fighting.get("level"),
                           "baselines": fighting.get("baselines", {})}
                fighting, ended, outcome = None, None, None
        sessions[instance] = state, fighting, ended, outcome


def _consolidate(rows, backend, feature_providers, metadata):
    unique = {}
    for row in rows:
        if row.get("kind") != "combat":
            continue
        win, loss = row.get("actual_win"), row.get("actual_hp_loss")
        if type(win) is not bool or type(loss) not in {int, float} or not np.isfinite(loss) or loss < 0 or (win and loss):
            metadata["invalid"] += 1
            continue
        bound = ("stage", "hp_before", "hp_after", "enemy_initial")
        if not all(key in row for key in bound) or row["hp_before"] - row["hp_after"] != loss or not valid_hp_loss(
                row["stage"], row["hp_before"], row["hp_after"], win, row["enemy_initial"]):
            metadata["invalid"] += 1
            continue
        game = row.get("match_id")
        turn = row.get("stage_round")
        if not game or not turn:
            metadata["invalid"] += 1
            continue
        values = row.get("baselines", {}).get(backend)
        if values is None and backend in feature_providers:
            values = feature_providers[backend](row)
        if values is None:
            metadata["missing_features"] += 1
            continue
        x = tuple(float(v) for v in values)
        if len(x) < 2 or not np.all(np.isfinite(x)) or x[1] < 0:
            raise ValueError("invalid baseline combat feature vector")
        key = str(game), str(turn)
        item = x, (int(win), loss)
        if key in unique and unique[key] != item:
            raise ValueError(f"conflicting calibration labels for match {key[0]}, round {key[1]}")
        unique[key] = item
    return unique


def build_datasets(refinery, telemetry, backend, *, seed=42, providers=None):
    from itertools import chain
    from collections import Counter

    raw = chain.from_iterable(records(path) for path in refinery)
    hud = chain.from_iterable(hud_combat(records(path), source_name=path.stem) for path in telemetry)
    metadata = Counter()
    unique = _consolidate(chain(raw, hud), backend, providers or {}, metadata)
    groups = sorted({game for game, _ in unique}, key=lambda game: sha256(f"{seed}:{game}".encode()).digest())
    if len(groups) < 2:
        raise ValueError(f"backend {backend} needs physically verified features from two independent games")
    cut = max(1, len(groups) // 5)
    validation = set(groups[:cut])
    partitions = [[], []]
    for key, row in sorted(unique.items()):
        partitions[key[0] in validation].append(row)
    result = []
    for partition in partitions:
        x, y = zip(*partition, strict=True)
        result.append((np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)))
    return tuple(result), dict(metadata) | {"train_games": len(groups) - cut, "validation_games": cut}
