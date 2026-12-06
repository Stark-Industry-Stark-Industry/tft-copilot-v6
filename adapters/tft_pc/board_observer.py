"""Apply calibrated health-bar crops and the prototype model to real frames."""
from .board_geometry import BoardGeometry
from .board_reconcile import Candidate, CellVotes, StableWindow, reconcile
from core.schema.models import UnitSnapshot


def find_health_anchors(image, hsv_bounds, size):
    import cv2
    import numpy as np
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.asarray(hsv_bounds[0], dtype=np.uint8), np.asarray(hsv_bounds[1], dtype=np.uint8))
    count, _, regions, _ = cv2.connectedComponentsWithStats(mask)
    min_w, max_w, min_h, max_h = size
    return [((x + w / 2) / width, (y + h / 2) / height)
            for x, y, w, h, area in regions[1:count]
            if min_w <= w / width <= max_w and min_h <= h / height <= max_h and area >= .55 * w * h]


class BoardObserver:
    def __init__(self, geometry: BoardGeometry, classifier, *, identities, traits_by_api, hsv_bounds,
                 size, frames=3, min_confidence=.35, item_icons=None, item_slots=(), emblem_traits=None):
        self.geometry, self.classifier = geometry, classifier
        self.identities, self.traits = identities, traits_by_api
        self.emblem_traits = emblem_traits or {}
        self.hsv_bounds, self.size, self.min_confidence = hsv_bounds, size, min_confidence
        self.item_icons, self.item_slots = item_icons, tuple(item_slots)
        if len(self.item_slots) > 3 or any(len(slot) != 4 or slot[0] >= slot[2] or slot[1] >= slot[3]
                                          for slot in self.item_slots):
            raise ValueError("provide up to three ordered item rectangles relative to the health bar")
        self.gate, self.votes = StableWindow(), CellVotes(frames)
        self.previous = {}
        self.active_scope = None
        self._last_ms = None

    def reset_visibility(self, *, new_game=False):
        if new_game:
            self.previous.clear()
        self.active_scope = None
        self._last_ms = None
        self.gate.scope = None
        self.votes.window.clear()

    def observe(self, image, *, timestamp_ms, owner, stage, seconds, capacity=None, trait_counts=None,
                expected_board_count=None, augment_capacity=0, inventory=None):
        scope = ("home", stage) if owner is None else ("scout", owner)
        if self._last_ms is not None and timestamp_ms <= self._last_ms:
            return None
        if self.active_scope != scope or (self._last_ms is not None and timestamp_ms - self._last_ms > 350):
            self.votes.window.clear()
            if self.active_scope != scope:
                self.gate.scope = None
            self.active_scope = scope
        self._last_ms = timestamp_ms
        window = self.gate.observe(scope, timestamp_ms, seconds)
        if window is None:
            return None
        height, width = image.shape[:2]
        anchors = find_health_anchors(image, self.hsv_bounds, self.size)
        mapping = self.geometry.locate(anchors)
        crops, cells = [], []
        for cell, index in mapping.items():
            x, y = anchors[index]
            offset = self.geometry.bench_offset if cell.startswith("bench:") else self.geometry.row_offsets[int(cell[0])]
            left, right = max(0, round((x - .025) * width)), min(width, round((x + .025) * width))
            top, bottom = max(0, round((y - .006) * height)), min(height, round((y + offset) * height))
            if right > left and bottom > top:
                crops.append(image[top:bottom, left:right])
                cells.append(cell)
        options = {}
        prior = self.previous.get(owner, {})
        for cell, ranked in zip(cells, self.classifier.rank(crops, top_k=4), strict=True):
            candidates = []
            equipment = self._items(image, anchors[mapping[cell]])
            for label, probability in ranked:
                api, _, star = label.partition("@")
                if api in self.identities and (not star or star in {"1", "2", "3", "4"}):
                    old = prior.get(cell)
                    items = equipment if equipment is not None else old.items if old and old.apiName == api else ()
                    candidates.append(Candidate(UnitSnapshot(apiName=api, stars=int(star or 1), items=items), probability))
            if candidates and candidates[0].probability >= self.min_confidence:
                options[cell] = tuple(candidates)
        voted = self.votes.append(options)
        if not voted:
            return None
        board_size = sum(not key.startswith("bench:") for key in voted)
        if expected_board_count is not None and board_size != expected_board_count:
            return None
        if expected_board_count is None and board_size < sum(not key.startswith("bench:") for key in prior):
            return None
        resolved = reconcile(voted, previous=prior, traits_by_api=self.traits, trait_counts=trait_counts,
                             capacity=None if capacity is None else capacity + augment_capacity,
                             inventory=inventory, emblem_traits=self.emblem_traits)
        if resolved is None:
            return None
        self.previous[owner] = resolved
        self.gate.mark(window)
        board = {cell: unit for cell, unit in resolved.items() if not cell.startswith("bench:")}
        bench = tuple(resolved.get(f"bench:{i}") for i in range(9))
        return board, bench


    def _items(self, image, anchor):
        if self.item_icons is None:
            return None
        height, width = image.shape[:2]
        x, y = anchor
        names = []
        for left, top, right, bottom in self.item_slots:
            x1, y1 = round((x + left) * width), round((y + top) * height)
            x2, y2 = round((x + right) * width), round((y + bottom) * height)
            if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
                continue
            name = self.item_icons.match(image[y1:y2, x1:x2])
            if name:
                names.append(name)
        return tuple(names)
