"""Extract bounded purchase, combat and decision labels from synchronized footage."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import json
from math import isfinite

from adapters.tft_pc.vision_pipeline import ConfiguredReader, Regions, VideoFileSource, shop_delta
from core.dsl.season import BASE_STAGE_DAMAGE
from core.schema.models import FsmState, GameState, UnitSnapshot


@dataclass(frozen=True, slots=True)
class Quality:
    width: int
    height: int
    anchor_scores: tuple[float, ...]
    occluded: bool = False
    jump: bool = False

    def passes(self) -> bool:
        return (self.height > 0 and abs(self.width / self.height - 16 / 9) < .015
                and bool(self.anchor_scores) and all(isfinite(score) and score >= .75 for score in self.anchor_scores)
                and not self.occluded and not self.jump)


@dataclass(frozen=True, slots=True)
class LabelFrame:
    state: GameState
    quality: Quality
    rival_board: dict[str, UnitSnapshot] | None = None
    combat_won: bool | None = None
    star_flash: tuple[int, ...] = ()
    offered: tuple[str, ...] = ()
    baseline_features: tuple[float, ...] = ()
    baselines: dict[str, tuple[float, ...]] = field(default_factory=dict)
    image: object = field(default=None, compare=False)


def valid_hp_loss(stage: int, before: int, after: int, won: bool, enemy_initial: int) -> bool:
    if min(stage, enemy_initial + 1, before + 1, after + 1) < 1 or after > before:
        return False
    loss = before - after
    if won:
        return loss == 0
    base = BASE_STAGE_DAMAGE[min(stage, len(BASE_STAGE_DAMAGE)) - 1]
    # Lethal damage is capped by the health seen before combat.
    return min(before, base + 1) <= loss <= min(before, base + enemy_initial)


def _board_wire(board):
    return {cell: unit.model_dump(mode="json") for cell, unit in board.items()}


class VideoRefinery:
    def __init__(self, prices, recipes=None):
        self.prices = prices
        self.recipes = recipes or {}

    def extract(self, frames):
        buffer = deque()
        precombat = deque()
        previous = None
        active = None
        combat_ended = None
        combat_evidence = None
        roll_start = None
        events = []
        emitted = set()
        disappearances = []

        def event(kind, timestamp, **data):
            key = (kind, timestamp)
            if key not in emitted:
                events.append({"kind": kind, "timestamp_ms": timestamp, **data})
                emitted.add(key)

        def purchases(window):
            before, after = window[0].state, window[-1].state
            if any(record.state.fsm_state != FsmState.PREP_HOME for record in window):
                return
            changes = sum(sum(x is not None and y is None for x, y in zip(a.state.shop, b.state.shop, strict=True))
                          for a, b in zip(window, window[1:]))
            if changes == 1 and not any(record.star_flash for record in window):
                for record in window[1:]:
                    matched = shop_delta(before, record.state, self.prices)
                    if matched:
                        changed_at = next(b.state.timestamp_ms for a, b in zip(window, window[1:])
                                          if a.state.shop[matched.shop_slot] and b.state.shop[matched.shop_slot] is None)
                        event("prototype", record.state.timestamp_ms, champion=matched.api_name, star=1,
                              bench_slot=matched.bench_slot, internal_shop_time=changed_at)
                        break
            flash = set(slot for record in window for slot in record.star_flash)
            if len(flash) == 1 and changes == 1 and before.stage_round == after.stage_round:
                slot, = flash
                old, new = before.bench[slot], after.bench[slot]
                if old and new and old.apiName == new.apiName and new.stars == old.stars + 1 and new.stars in (2, 3):
                    removed = sum(unit is not None and unit.apiName == old.apiName and unit.stars == old.stars
                                  and other is None for unit, other in zip(before.bench, after.bench, strict=True))
                    shops = [(a.state.shop[i], b.state.timestamp_ms) for a, b in zip(window, window[1:])
                             for i in range(5) if a.state.shop[i] is not None and b.state.shop[i] is None]
                    if removed == 2 and shops[0][0] == new.apiName and before.gold is not None and after.gold is not None:
                        if before.gold - after.gold == self.prices.get(new.apiName):
                            event("prototype", after.timestamp_ms, champion=new.apiName, star=new.stars, bench_slot=slot,
                                  internal_shop_time=shops[0][1])

        for current in frames:
            state = current.state
            timestamp = state.timestamp_ms
            if not current.quality.passes() or (previous and timestamp <= previous.state.timestamp_ms):
                buffer.clear()
                precombat.clear()
                previous = active = combat_ended = combat_evidence = roll_start = None
                continue
            buffer.append(current)
            precombat.append(current)
            while precombat and timestamp - precombat[0].state.timestamp_ms > 550:
                precombat.popleft()
            while len(buffer) > 1 and timestamp - buffer[0].state.timestamp_ms > 400:
                horizon = [row for row in buffer if row.state.timestamp_ms - buffer[0].state.timestamp_ms <= 400]
                purchases(horizon)
                buffer.popleft()

            if previous:
                old = previous.state
                if old.fsm_state == state.fsm_state == FsmState.PREP_HOME and old.stage_round == state.stage_round:
                    gone = sum(a is not None and b is None for a, b in zip(old.shop, state.shop, strict=True))
                    disappearances.extend([timestamp] * gone)
                if state.fsm_state == FsmState.COMBAT_HOME and old.fsm_state != FsmState.COMBAT_HOME:
                    nearest = [entry for entry in precombat if entry.rival_board is not None and entry.state.board
                               and entry.state.stage_round == state.stage_round and 200 <= timestamp - entry.state.timestamp_ms <= 550]
                    active = nearest[0] if nearest else (current if current.rival_board and state.board else None)
                    combat_ended = combat_evidence = None
                    if active and int((state.stage_round or "1-1").split("-")[0]) >= 5:
                        event("positioning", timestamp, label=_board_wire(active.state.board),
                              rival=_board_wire(active.rival_board), state=previous.state.model_dump(mode="json"))
                if old.fsm_state == FsmState.COMBAT_HOME and state.fsm_state != FsmState.COMBAT_HOME:
                    combat_ended = timestamp
                if active and current.combat_won is not None:
                    combat_evidence = current.combat_won
                if (active and combat_ended is not None and timestamp - combat_ended >= 1800
                        and active.state.hp is not None and state.hp is not None
                        and active.state.stage_round
                        and state.fsm_state in {FsmState.PREP_HOME, FsmState.GAME_OVER}):
                    outcome = current.combat_won if current.combat_won is not None else combat_evidence
                    if outcome is None:
                        previous = current
                        continue
                    stage = int(active.state.stage_round.split("-")[0])
                    if valid_hp_loss(stage, active.state.hp, state.hp, outcome, len(active.rival_board)):
                        event("combat", timestamp, board_a=_board_wire(active.state.board), board_b=_board_wire(active.rival_board),
                              actual_win=outcome, actual_hp_loss=active.state.hp - state.hp,
                              baseline_features=active.baseline_features, baselines=active.baselines,
                              stage=stage, stage_round=active.state.stage_round, hp_before=active.state.hp,
                              hp_after=state.hp, enemy_initial=len(active.rival_board),
                              level_a=active.state.level)
                    active = combat_ended = combat_evidence = None
                if old.fsm_state == FsmState.AUGMENT_PICK and state.fsm_state == FsmState.PREP_HOME:
                    chosen = (set(state.augments) - set(old.augments)) - {None}
                    if len(chosen) == 1 and len(previous.offered) == 3 and chosen <= set(previous.offered):
                        event("augment", timestamp, offered=previous.offered, label=next(iter(chosen)),
                              state=old.model_dump(mode="json"))
                if old.fsm_state == state.fsm_state == FsmState.PREP_HOME:
                    removed = Counter(item.apiName for item in old.item_bench) - Counter(item.apiName for item in state.item_bench)
                    parts = tuple(sorted(removed.elements()))
                    if len(parts) == 2 and parts in self.recipes and timestamp - old.timestamp_ms <= 1000:
                        item = self.recipes[parts]
                        destinations = [cell for cell, unit in state.board.items() if cell in old.board
                                        and old.board[cell].apiName == unit.apiName
                                        and Counter(unit.items)[item] > Counter(old.board[cell].items)[item]]
                        if len(destinations) == 1:
                            event("slam", timestamp, label={"components": parts, "cell": destinations[0]},
                                  state=old.model_dump(mode="json"))
                is_roll = (old.fsm_state == state.fsm_state == FsmState.PREP_HOME and old.stage_round == state.stage_round
                           and all(a != b for a, b in zip(old.shop, state.shop, strict=True))
                           and old.gold is not None and state.gold is not None and old.gold - state.gold == 2)
                if is_roll:
                    roll_start = roll_start or old
                elif roll_start and old.gold is not None and old.shop != state.shop:
                    event("roll_floor", old.timestamp_ms, gold_start=roll_start.gold, label=old.gold,
                          state=roll_start.model_dump(mode="json"))
                    roll_start = None
            previous = current
        if buffer:
            for index in range(len(buffer)):
                purchases(list(buffer)[index:])
        if roll_start and previous and previous.state.gold is not None:
            event("roll_floor", previous.state.timestamp_ms, gold_start=roll_start.gold, label=previous.state.gold,
                  state=roll_start.model_dump(mode="json"))
        from bisect import bisect_left, bisect_right
        verified = []
        for row in events:
            if "internal_shop_time" in row:
                timestamp = row.pop("internal_shop_time")
                start = bisect_left(disappearances, timestamp - 400)
                end = bisect_right(disappearances, timestamp + 400)
                if end - start != 1:
                    continue
            verified.append(row)
        return sorted(verified, key=lambda record: record["timestamp_ms"])


def open_observations(path: Path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        yield LabelFrame(state=GameState.model_validate(row["state"]), quality=Quality(**row["quality"]),
                         rival_board={k: UnitSnapshot.model_validate(v) for k, v in row["rival_board"].items()}
                         if row.get("rival_board") is not None else None, combat_won=row.get("combat_won"),
                         star_flash=tuple(row.get("star_flash", ())), offered=tuple(row.get("offered", ())),
                         baseline_features=tuple(row.get("baseline_features", ())),
                         baselines={key: tuple(value) for key, value in row.get("baselines", {}).items()})


def _scene_similarity(left, right):
    import cv2
    mean_a = cv2.GaussianBlur(left, (7, 7), 1.5)
    mean_b = cv2.GaussianBlur(right, (7, 7), 1.5)
    variance_a = cv2.GaussianBlur(left * left, (7, 7), 1.5) - mean_a * mean_a
    variance_b = cv2.GaussianBlur(right * right, (7, 7), 1.5) - mean_b * mean_b
    covariance = cv2.GaussianBlur(left * right, (7, 7), 1.5) - mean_a * mean_b
    c1, c2 = (255 * .01) ** 2, (255 * .03) ** 2
    numerator = (2 * mean_a * mean_b + c1) * (2 * covariance + c2)
    denominator = (mean_a * mean_a + mean_b * mean_b + c1) * (variance_a + variance_b + c2)
    return float((numerator / denominator).mean())


def observe_video(path, config, catalog, anchors):
    import cv2
    import numpy as np
    layout = Regions()
    detector = ConfiguredReader(config, catalog)
    from adapters.tft_pc.vision_pipeline import ScreenFirewall
    firewall = ScreenFirewall()
    templates = [(name, cv2.imread(str(anchors.parent / value), cv2.IMREAD_GRAYSCALE))
                 for name, value in json.loads(anchors.read_bytes()).items()]
    if not templates or any(image is None for _, image in templates):
        raise ValueError("provide readable reference anchors from actual footage")
    prior = None
    for frame in VideoFileSource(path):
        height, width = frame.image.shape[:2]
        observation, details = detector.read_with_details(frame)
        state = firewall.observe(observation, frame.timestamp_ms)
        scores = []
        for name, template in templates:
            crop = layout.crops(frame.image, name)[0]
            gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), template.shape[::-1])
            scores.append(float(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)[0, 0]))
        current = cv2.resize(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY), (96, 54)).astype(np.float32)
        jump = False
        if prior is not None:
            last_state, last_image = prior
            elapsed = (state.timestamp_ms - last_state.timestamp_ms) / 1000
            if state.prep_seconds_left is not None and last_state.prep_seconds_left is not None:
                clock_delta = last_state.prep_seconds_left - state.prep_seconds_left
                jump = (state.stage_round == last_state.stage_round
                        and state.fsm_state == last_state.fsm_state == FsmState.PREP_HOME
                        and (clock_delta > elapsed + 1.4 or clock_delta < -1))
            jump |= elapsed <= 0 or elapsed > .22 or (
                state.fsm_state == last_state.fsm_state and state.stage_round == last_state.stage_round
                and _scene_similarity(current, last_image) < .22)
        prior = state, current
        yield LabelFrame(state, Quality(width, height, tuple(scores), occluded=min(scores) < .75, jump=jump), **details)


def save_datasets(video: Path | None, events, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    prototypes = [row for row in events if row["kind"] == "prototype"]
    labels = sorted({(row["champion"], row["star"]) for row in prototypes})
    if video and prototypes:
        import cv2
        capture = cv2.VideoCapture(str(video))
        layout = Regions()
        images, targets = [], []
        try:
            for row in prototypes:
                capture.set(cv2.CAP_PROP_POS_MSEC, row["timestamp_ms"])
                ok, frame = capture.read()
                if not ok:
                    continue
                crop = layout.crops(frame, "bench")[row["bench_slot"]]
                crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (64, 64))
                images.append(crop.transpose(2, 0, 1).astype(np.float32) / 255)
                targets.append(labels.index((row["champion"], row["star"])))
            if images:
                np.savez_compressed(output / "prototypes.npz", x=np.stack(images), y=np.asarray(targets, dtype=np.int64))
                (output / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
        finally:
            capture.release()
    combat = [row for row in events if row["kind"] == "combat" and len(row["baseline_features"]) >= 2]
    if combat:
        np.savez_compressed(output / "combat.npz",
                            x=np.asarray([row["baseline_features"] for row in combat], dtype=np.float32),
                            y=np.asarray([[row["actual_win"], row["actual_hp_loss"]] for row in combat], dtype=np.float32))
    with (output / "events.jsonl").open("w", encoding="utf-8") as stream:
        for row in events:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--match-id", help="Stable identifier used for calibration train/validation grouping")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.observations and not (args.video and args.vision and args.anchors):
        parser.error("provide --observations or real video with --vision and --anchors")
    catalog = json.loads(args.catalog.read_bytes())
    prices = {api: item["cost"] for api, item in catalog["champions"].items()}
    matrix = catalog["recipe_matrix"]
    axes, grid = matrix["components"], matrix["items"]
    recipes = {tuple(sorted((a, b))): grid[i][j] for i, a in enumerate(axes) for j, b in enumerate(axes)}
    frames = open_observations(args.observations) if args.observations else observe_video(
        args.video, args.vision, args.catalog, args.anchors)
    events = VideoRefinery(prices, recipes).extract(frames)
    for event in events:
        event["match_id"] = args.match_id or (args.video or args.observations).stem
        event["set_number"] = catalog["set_number"]
    save_datasets(args.video, events, args.output)
    print(json.dumps(dict(Counter(row["kind"] for row in events))))


if __name__ == "__main__":
    main()
