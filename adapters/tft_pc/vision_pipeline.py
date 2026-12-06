"""Read-only capture, recognizer ports and a home-board state firewall."""
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from time import monotonic_ns
from typing import Protocol
import json
import re

from core.schema.models import FsmState, GameState, ItemSnapshot, ItemSource, OpponentSnapshot, UnitSnapshot


@dataclass(frozen=True, slots=True)
class Frame:
    image: object
    timestamp_ms: int


class FrameSource(Protocol):
    def __iter__(self) -> Iterator[Frame]: ...


class VideoFileSource:
    def __init__(self, path: Path):
        self.path = path

    def __iter__(self):
        import cv2
        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened():
                raise OSError(f"cannot open video {self.path}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise ValueError("video has no valid frame rate")
            index = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    return
                position = capture.get(cv2.CAP_PROP_POS_MSEC)
                yield Frame(image, round(position if position > 0 else index * 1000 / fps))
                index += 1
        finally:
            capture.release()


class CaptureCardSource:
    def __init__(self, device: int = 0):
        self.device = device

    def __iter__(self):
        import cv2
        capture = cv2.VideoCapture(self.device, cv2.CAP_DSHOW)
        try:
            if not capture.isOpened():
                raise OSError(f"cannot open capture card {self.device}")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            capture.set(cv2.CAP_PROP_FPS, 60)
            while True:
                ok, image = capture.read()
                if not ok:
                    raise OSError("capture card disconnected")
                yield Frame(image, monotonic_ns() // 1_000_000)
        finally:
            capture.release()


def find_game_window(executable: str = "League of Legends.exe") -> tuple[int, tuple[int, int, int, int]]:
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD))
    user32.IsWindowVisible.argtypes = (wintypes.HWND,)
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    user32.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
    candidates = []
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = (callback, wintypes.LPARAM)

    @callback
    def enumerate_window(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = kernel.OpenProcess(0x1000, False, pid.value)
        if not handle:
            return True
        try:
            name = ctypes.create_unicode_buffer(32768)
            length = wintypes.DWORD(len(name))
            if kernel.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(length)):
                if Path(name.value).name.casefold() == executable.casefold():
                    rect, origin = wintypes.RECT(), wintypes.POINT()
                    if user32.GetClientRect(hwnd, ctypes.byref(rect)) and user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                        if rect.right and rect.bottom:
                            candidates.append((int(hwnd), (origin.x, origin.y, rect.right, rect.bottom)))
        finally:
            kernel.CloseHandle(handle)
        return True

    user32.EnumWindows(enumerate_window, 0)
    if not candidates:
        raise OSError(f"no visible {executable} window")
    return max(candidates, key=lambda pair: pair[1][2] * pair[1][3])


class WGCWindowSource:
    def __init__(self, hwnd: int | None = None):
        self.hwnd = hwnd

    def __iter__(self):
        from windows_capture import WindowsCapture
        hwnd = self.hwnd if self.hwnd is not None else find_game_window()[0]
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, draw_border=False)
        frames: Queue[Frame] = Queue(maxsize=1)
        closed = Event()

        @capture.event
        def on_frame_arrived(frame, _capture_control):
            item = Frame(frame.convert_to_bgr().frame_buffer.copy(), monotonic_ns() // 1_000_000)
            try:
                frames.get_nowait()
            except Empty:
                pass
            frames.put_nowait(item)

        @capture.event
        def on_closed():
            closed.set()

        control = capture.start_free_threaded()
        try:
            while not closed.is_set():
                try:
                    yield frames.get(timeout=.5)
                except Empty:
                    continue
        finally:
            if not closed.is_set():
                control.stop()


class Regions:
    def __init__(self, path: Path | None = None):
        self.areas = json.loads((path or Path(__file__).with_name("roi_1080p.json")).read_bytes())["areas"]

    def pixels(self, name: str, width: int, height: int) -> tuple[tuple[int, int, int, int], ...]:
        if min(width, height) < 1:
            raise ValueError("invalid frame size")
        return tuple(tuple(round(value * (width if i % 2 == 0 else height))
                           for i, value in enumerate(rect)) for rect in self.areas[name])

    def crops(self, frame, name: str):
        height, width = frame.shape[:2]
        return tuple(frame[y1:y2, x1:x2] for x1, y1, x2, y2 in self.pixels(name, width, height))


@dataclass(frozen=True, slots=True)
class Observation:
    phase: FsmState
    home_badge: bool = False
    returning_control: bool = False
    scouted_id: str | None = None
    fields: Mapping = field(default_factory=dict)
    swords: tuple[str, ...] | None = None
    alive_opponents: tuple[str, ...] | None = None


class ScreenFirewall:
    def __init__(self):
        self.state = GameState(state_epoch=0, timestamp_ms=0, fsm_state=FsmState.LOBBY)

    def observe(self, observation: Observation, timestamp_ms: int) -> GameState:
        previous = self.state
        if timestamp_ms < previous.timestamp_ms:
            return previous.model_copy(deep=True)
        phase = observation.phase
        if phase == FsmState.PREP_HOME and (not observation.home_badge or observation.returning_control):
            phase = FsmState.PREP_SCOUTING
        updated = previous.model_dump()
        updated["fsm_state"] = phase
        updated["scouted_opponent"] = observation.scouted_id if phase == FsmState.PREP_SCOUTING else None
        if previous.fsm_state == FsmState.GAME_OVER and phase in {FsmState.LOBBY, FsmState.LOADING}:
            updated = GameState(state_epoch=previous.state_epoch, timestamp_ms=previous.timestamp_ms,
                                fsm_state=phase).model_dump()
        if observation.alive_opponents is not None and (observation.home_badge or phase == FsmState.PREP_SCOUTING):
            updated["alive_opponents"] = observation.alive_opponents
        if phase == FsmState.PREP_SCOUTING and observation.scouted_id:
            opponent_fields = {key: value for key, value in observation.fields.items()
                               if key in {"board", "hp", "level", "gold", "eliminated"}}
            if opponent_fields:
                old = previous.opponent_cache.get(observation.scouted_id)
                old_fields = old.model_dump(exclude={"state_epoch", "timestamp_ms"}) if old else None
                snapshot = OpponentSnapshot(state_epoch=previous.state_epoch + 1, timestamp_ms=timestamp_ms,
                                            **((old_fields or {}) | opponent_fields))
                if snapshot.model_dump(exclude={"state_epoch", "timestamp_ms"}) != old_fields:
                    updated["opponent_cache"][observation.scouted_id] = snapshot
        elif phase == FsmState.PREP_HOME:
            updated.update({key: value for key, value in observation.fields.items()
                            if key in GameState.model_fields and key not in {
                                "state_epoch", "timestamp_ms", "fsm_state", "opponent_cache", "eligible_opponents",
                                "alive_opponents", "scouted_opponent", "prep_timer_observed_ms"}})
            if observation.fields.get("prep_seconds_left") is not None and (
                    updated["prep_seconds_left"] != previous.prep_seconds_left or
                    updated["stage_round"] != previous.stage_round or previous.prep_timer_observed_ms is None):
                updated["prep_timer_observed_ms"] = timestamp_ms
            if observation.swords is not None:
                updated["eligible_opponents"] = observation.swords
        elif phase == FsmState.AUGMENT_PICK:
            if previous.fsm_state != phase or observation.fields.get("stage_round", previous.stage_round) != previous.stage_round:
                updated["offered_augments"] = (None, None, None)
            if "stage_round" in observation.fields:
                updated["stage_round"] = observation.fields["stage_round"]
            if observation.fields.get("offered_augments"):
                updated["offered_augments"] = observation.fields["offered_augments"]
        elif phase == FsmState.COMBAT_HOME and observation.home_badge and not observation.returning_control:
            if previous.fsm_state != FsmState.COMBAT_HOME:
                updated["combat_won"] = None
                updated["rival_board"] = None
            updated.update({key: value for key, value in observation.fields.items()
                            if key in {"hp", "stage_round", "rival_board", "combat_won"}})
        if phase != FsmState.AUGMENT_PICK:
            updated["offered_augments"] = (None, None, None)
        if phase == FsmState.PREP_HOME and previous.fsm_state not in {FsmState.COMBAT_HOME, FsmState.PREP_HOME}:
            updated["combat_won"] = observation.fields.get("combat_won")
        changed = updated != previous.model_dump()
        updated["state_epoch"] += int(changed)
        updated["timestamp_ms"] = timestamp_ms
        self.state = GameState.model_validate(updated)
        return self.state.model_copy(deep=True)


@dataclass(frozen=True, slots=True)
class Purchase:
    api_name: str
    shop_slot: int
    bench_slot: int


def shop_delta(before: GameState, after: GameState, prices: Mapping[str, int], *, window_ms: int = 400) -> Purchase | None:
    if (before.stage_round != after.stage_round or before.fsm_state != FsmState.PREP_HOME
            or after.fsm_state != FsmState.PREP_HOME or before.gold is None or after.gold is None
            or not 0 < after.timestamp_ms - before.timestamp_ms <= window_ms):
        return None
    shop_changes = [i for i in range(5) if before.shop[i] != after.shop[i]]
    bench_changes = [i for i in range(9) if before.bench[i] != after.bench[i]]
    if len(shop_changes) != 1 or len(bench_changes) != 1:
        return None
    k, j = shop_changes[0], bench_changes[0]
    api = before.shop[k]
    if (api is not None and api in prices and after.shop[k] is None and before.gold - after.gold == prices[api]
            and before.bench[j] is None and after.bench[j] == UnitSnapshot(apiName=api)):
        return Purchase(api, k, j)
    return None


class ShopDeltaTracker:
    def __init__(self, prices: Mapping[str, int]):
        self.prices = dict(prices)
        self.history = deque()
        self.last_purchase: Purchase | None = None
        self._last_timestamp: int | None = None

    def observe(self, state: GameState) -> Purchase | None:
        timestamp = state.timestamp_ms
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            return None
        self._last_timestamp = timestamp
        while self.history and (timestamp - self.history[0].timestamp_ms > 400
                                or self.history[0].stage_round != state.stage_round):
            self.history.popleft()
        self.last_purchase = None
        if state.fsm_state != FsmState.PREP_HOME:
            self.history.clear()
            return None
        for previous in reversed(self.history):
            match = shop_delta(previous, state, self.prices)
            if match:
                self.history.clear()
                self.last_purchase = match
                break
        self.history.append(state)
        return self.last_purchase


class OnnxClassifier:
    def __init__(self, weights: Path, labels: Iterable[str], *, threshold: float = .8, size=(32, 32), channels=3):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.labels = tuple(labels)
        self.threshold, self.size, self.channels = threshold, size, channels

    def rank(self, images, *, top_k=1):
        import cv2
        import numpy as np
        if not images:
            return ()
        crops = [cv2.resize(image, self.size) for image in images]
        if self.channels == 1:
            crops = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[..., None] for image in crops]
        else:
            crops = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in crops]
        batch = np.asarray(crops, dtype=np.float32).transpose(0, 3, 1, 2) / 255
        logits = np.asarray(self.session.run(None, {self.input_name: batch})[0], dtype=np.float32)
        if logits.shape != (len(images), len(self.labels)):
            raise ValueError("classifier output and labels do not agree")
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return tuple(tuple((self.labels[int(i)], float(row[i])) for i in
                           np.argsort(-row, kind="stable")[:top_k]) for row in probs)

    def classify(self, images):
        return tuple(ranked[0][0] if ranked[0][1] >= self.threshold else None for ranked in self.rank(images))


class DigitCNN(OnnxClassifier):
    def __init__(self, weights: Path, *, threshold: float = .85, size=(24, 24)):
        super().__init__(weights, map(str, range(10)), threshold=threshold, size=size, channels=1)

    def read_number(self, image):
        import cv2
        from itertools import groupby
        channel = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
        _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        active = (mask > 0).sum(axis=0) >= max(2, mask.shape[0] // 6)
        segments = [list(group) for foreground, group in groupby(range(len(active)), key=active.__getitem__)
                    if foreground]
        if not 1 <= len(segments) <= 3 or any(len(segment) < 2 for segment in segments):
            return None
        digits = self.classify(tuple(image[:, seg[0]:seg[-1] + 1] for seg in segments))
        return "".join(digits) if all(digit is not None for digit in digits) else None


class ChineseOCR:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR()

    def __call__(self, image) -> str:
        result, _ = self.engine(image)
        return " ".join(line[1] for line in (result or ()) if line[2] >= .65)


class ObservationReader(Protocol):
    def read(self, frame: Frame) -> Observation: ...


class VisionPipeline:
    def __init__(self, reader: ObservationReader, prices: Mapping[str, int] | None = None):
        self.reader = reader
        self.firewall = ScreenFirewall()
        self.shop = ShopDeltaTracker(prices if prices is not None else getattr(reader, "prices", {}))

    def run(self, source: FrameSource) -> Iterator[GameState]:
        for frame in source:
            state = self.firewall.observe(self.reader.read(frame), frame.timestamp_ms)
            self.shop.observe(state)
            yield state


def emblem_trait_index(catalog, overrides=None):
    traits = catalog.get("traits", {})
    localized = {row.get("en_us", {}).get("name"): api for api, row in traits.items()}
    resolved = {}
    for item, row in catalog.get("items", {}).items():
        if row.get("category") != "EMBLEM":
            continue
        stem = item.removesuffix("_Emblem")
        name = (row.get("en_us", {}).get("name") or "").removesuffix(" Emblem")
        link = tuple(trait for trait in row.get("associatedTraits", ()) if trait in traits)
        if not link and stem in traits:
            link = (stem,)
        if not link and name in localized:
            link = (localized[name],)
        if link:
            resolved[item] = link
    for item, values in (overrides or {}).items():
        links = (values,) if isinstance(values, str) else tuple(values)
        if item not in catalog.get("items", {}) or any(trait not in traits for trait in links):
            raise ValueError(f"unknown emblem or trait in {item}")
        resolved[item] = links
    return resolved


class ConfiguredReader:
    """Phase and glyph models are explicit deployment artifacts; OCR is a per-region fallback."""
    def __init__(self, config: Path, catalog: Path, regions: Regions | None = None):
        specs = json.loads(config.read_bytes())
        self.regions = regions or Regions(config.parent / specs["regions"] if specs.get("regions") else None)
        self.ocr = ChineseOCR()
        catalog_data = json.loads(catalog.read_bytes())
        champions = catalog_data["champions"]
        self.names = {row["zh_cn"]["name"]: api for api, row in champions.items() if row["zh_cn"]["name"]}
        self.prices = {api: row["cost"] for api, row in champions.items()}
        self.identities = frozenset(champions)
        self.phase = self._classifier(config, specs["phase"])
        self.markers = {name: self._classifier(config, specs[name]) for name in
                        ("home_badge", "return_home", "bench", "board", "rival_board", "items", "augments",
                         "combat_result", "star_flash") if name in specs}
        self.trait_counts = self._classifier(config, specs["trait_counts"]) if specs.get("trait_counts") else None
        self.equipment_inventory = (self._classifier(config, specs["equipment_inventory"])
                                    if specs.get("equipment_inventory") else None)
        self.augment_pillar = self._classifier(config, specs["augment_pillar"]) if specs.get("augment_pillar") else None
        self.icons = self._classifier(config, specs["shop"]) if specs.get("shop") else None
        self.digits = DigitCNN(config.parent / specs["digits"]) if "digits" in specs else None
        self.opponents = self._classifier(config, specs["opponents"]) if specs.get("opponents") else None
        self.swords = self._classifier(config, specs["swords"]) if specs.get("swords") else None
        self.alive_opponents = self._classifier(config, specs["alive_opponents"]) if specs.get("alive_opponents") else None
        self.board_observer = None
        board3d = specs.get("board3d")
        if board3d:
            from .board_geometry import BoardGeometry
            from .board_observer import BoardObserver
            profile = dict(board3d["prototype"])
            if isinstance(profile["labels"], str):
                names = json.loads((config.parent / profile["labels"]).read_bytes())
                profile["labels"] = [f"{api}@{stars}" for api, stars in names]
            traits = {row["en_us"]["name"]: api for api, row in catalog_data.get("traits", {}).items()
                      if row.get("en_us", {}).get("name")}
            icons = None
            if board3d.get("item_slots"):
                from .item_icons import ItemIcons
                icons = ItemIcons(catalog.parent, catalog_data["items"])
            self.board_observer = BoardObserver(
                BoardGeometry.load(config.parent / board3d["geometry"]), self._classifier(config, profile),
                identities=self.identities, traits_by_api={key: {traits.get(name, name) for name in row.get("traits", ())}
                                                          for key, row in champions.items()},
                hsv_bounds=board3d["hsv_bounds"], size=board3d["health_bar_size"],
                frames=board3d.get("vote_frames", 3), min_confidence=board3d.get("min_confidence", .35),
                item_icons=icons, item_slots=board3d.get("item_slots", ()),
                emblem_traits=emblem_trait_index(catalog_data, board3d.get("emblem_traits", {})))


    @staticmethod
    def _classifier(config, spec):
        return OnnxClassifier(config.parent / spec["weights"], spec["labels"], threshold=spec.get("threshold", .8),
                              size=tuple(spec.get("size", (32, 32))))

    def _read_regions(self, name, frame):
        model = self.markers.get(name)
        return model.classify(self.regions.crops(frame.image, name)) if model else ()

    def _units(self, name, frame):
        values = self._read_regions(name, frame)
        if not values or any(value is None for value in values):
            return None
        units = []
        for value in values:
            if value == "EMPTY":
                units.append(None)
                continue
            api, _, stars = value.partition("@")
            units.append(UnitSnapshot(apiName=api, stars=int(stars or 1)))
        return tuple(units)

    @staticmethod
    def _layout(units):
        return {f"{index // 7},{index % 7}": unit for index, unit in enumerate(units) if unit}

    def _stage_fields(self, frame):
        stage = re.search(r"\d{1,2}[-－]\d{1,2}", self.ocr(self.regions.crops(frame.image, "stage")[0]))
        if stage:
            phase_parts = tuple(map(int, stage[0].replace("－", "-").split("-")))
            if min(phase_parts) >= 1:
                return {"stage_round": f"{phase_parts[0]}-{phase_parts[1]}"}
        return {}

    def _alive(self, frame):
        if not self.alive_opponents:
            return None
        value = self.alive_opponents.classify(self.regions.crops(frame.image, "opponents"))[0]
        return None if value is None else () if value == "NONE" else tuple(dict.fromkeys(value.split("|")))

    def read(self, frame: Frame) -> Observation:
        return self.read_with_details(frame)[0]

    def read_with_details(self, frame: Frame):
        details = {}
        label = self.phase.classify((frame.image,))[0]
        if label is None:
            return Observation(FsmState.LOADING), details
        phase = FsmState(label)
        if phase == FsmState.PREP_SCOUTING:
            target = self.opponents.classify(self.regions.crops(frame.image, "opponents"))[0] if self.opponents else None
            hp = re.search(r"\b\d{1,3}\b", self.ocr(self.regions.crops(frame.image, "hp")[0])) if target else None
            fields = {"hp": int(hp[0])} if hp else {}
            units = self._units("board", frame)
            if units is not None:
                fields["board"] = self._layout(units)
            if self.board_observer:
                if target:
                    if target in self.board_observer.previous:
                        fields.pop("board", None)
                    observed = self.board_observer.observe(frame.image, timestamp_ms=frame.timestamp_ms,
                                                           owner=target, stage=None, seconds=None)
                    if observed is not None:
                        fields["board"] = observed[0]
                else:
                    self.board_observer.reset_visibility()
            return Observation(phase, returning_control=True, scouted_id=target, fields=fields,
                               alive_opponents=self._alive(frame)), details
        if phase not in {FsmState.PREP_HOME, FsmState.COMBAT_HOME}:
            if self.board_observer:
                self.board_observer.reset_visibility(new_game=phase in {FsmState.LOBBY, FsmState.GAME_OVER})
            if phase == FsmState.AUGMENT_PICK:
                offered = self._read_regions("augments", frame)
                fields = self._stage_fields(frame)
                if len(offered) == 3 and all(offered):
                    details["offered"] = offered
                    fields["offered_augments"] = offered
                return Observation(phase, fields=fields), details
            return Observation(phase), details
        fields = self._stage_fields(frame)
        for field_name, roi in (("gold", "gold"), ("hp", "hp"), ("level", "level"), ("xp", "xp"),
                                ("prep_seconds_left", "clock")):
            crop = self.regions.crops(frame.image, roi)[0]
            numeral = self.digits.read_number(crop) if self.digits is not None else None
            match = re.search(r"\b\d{1,3}\b", self.ocr(crop)) if numeral is None else None
            if numeral is not None or match:
                number = int(numeral if numeral is not None else match[0])
                if field_name not in {"level", "hp"} or (1 <= number <= 15 if field_name == "level" else number <= 100):
                    fields[field_name] = number
        swords = None
        if phase == FsmState.PREP_HOME:
            crops = self.regions.crops(frame.image, "shop")
            recognized = self.icons.classify(self.regions.crops(frame.image, "shop_cards")) if self.icons else (None,) * 5
            fields["shop"] = tuple(api if api in self.identities else self.names.get(self.ocr(crop).strip())
                                   for api, crop in zip(recognized, crops, strict=True))
            if self.swords:
                raw = self.swords.classify(self.regions.crops(frame.image, "swords"))[0]
                swords = tuple(raw.split("|")) if raw and raw != "NONE" else None
        bench = self._units("bench", frame)
        if bench is not None:
            fields["bench"] = bench
        units = self._units("board", frame)
        if units is not None:
            fields["board"] = self._layout(units)
        rival = self._units("rival_board", frame)
        if rival is not None:
            details["rival_board"] = self._layout(rival)
            if phase == FsmState.COMBAT_HOME:
                fields["rival_board"] = details["rival_board"]
        items = self._read_regions("items", frame)
        if items and all(item is not None for item in items):
            def item_snapshot(raw):
                api, separator, source = raw.partition("@")
                return ItemSnapshot(apiName=api, source=ItemSource(source) if separator else ItemSource.UNKNOWN)
            fields["item_bench"] = tuple(item_snapshot(raw) for raw in items if raw != "EMPTY")
        if self.augment_pillar and phase == FsmState.PREP_HOME:
            occupied = self.augment_pillar.classify(self.regions.crops(frame.image, "augment_pillar"))
            if len(occupied) == 3 and all(occupied):
                fields["augments"] = tuple(None if raw == "EMPTY" else raw for raw in occupied)
        flashes = self._read_regions("star_flash", frame)
        if flashes:
            details["star_flash"] = tuple(index for index, label in enumerate(flashes) if label == "FLASH")
        result = self._read_regions("combat_result", frame)
        if result and result[0] in {"WIN", "LOSS"}:
            details["combat_won"] = result[0] == "WIN"
            fields["combat_won"] = details["combat_won"]
        home = self._read_regions("home_badge", frame)
        returning = self._read_regions("return_home", frame)
        home_confirmed = home[0] == "HOME" if home else label in {"PREP_HOME", "COMBAT_HOME"}
        return_control = returning == ("RETURN",)
        if phase == FsmState.PREP_HOME and home_confirmed and not return_control and self.trait_counts:
            trait_label = self.trait_counts.classify(self.regions.crops(frame.image, "traits"))[0]
            if trait_label:
                parts = [entry.split("@", 1) for entry in trait_label.split("|")]
                if all(len(part) == 2 and part[1].isdecimal() for part in parts):
                    fields["active_traits"] = {name: int(count) for name, count in parts}
        if self.board_observer:
            if phase == FsmState.PREP_HOME and home_confirmed and not return_control and "stage_round" in fields:
                if None in self.board_observer.previous:
                    fields.pop("board", None)
                    fields.pop("bench", None)
                inventory = None
                if self.equipment_inventory:
                    inventory_label = self.equipment_inventory.classify(self.regions.crops(frame.image, "items"))[0]
                    parts = [entry.split("@", 1) for entry in inventory_label.split("|")] if inventory_label else ()
                    if parts and all(len(part) == 2 and part[1].isdecimal() for part in parts):
                        inventory = {name: int(count) for name, count in parts}
                observed = self.board_observer.observe(
                    frame.image, timestamp_ms=frame.timestamp_ms, owner=None, stage=fields["stage_round"],
                    seconds=fields.get("prep_seconds_left"), capacity=fields.get("level"),
                    trait_counts=fields.get("active_traits"), inventory=inventory)
                if observed is not None:
                    fields["board"], fields["bench"] = observed
            else:
                self.board_observer.reset_visibility()
        return Observation(phase, home_badge=home_confirmed, returning_control=return_control,
                           fields=fields, swords=swords, alive_opponents=self._alive(frame)), details
