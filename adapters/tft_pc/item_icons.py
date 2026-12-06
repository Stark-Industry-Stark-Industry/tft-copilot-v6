"""Alpha-weighted matching against the existing official item icon catalog."""
from pathlib import Path

import numpy as np
from PIL import Image


class ItemIcons:
    def __init__(self, assets_dir: Path, catalog, *, threshold=.9, margin=.015):
        self.threshold, self.margin = threshold, margin
        icons = []
        for api, item in catalog.items():
            asset = item.get("asset", {}).get("path")
            if not asset or item.get("category") in {"COMPONENT", "CONSUMABLE"}:
                continue
            path = assets_dir / asset
            if not path.is_file():
                continue
            with Image.open(path) as source:
                pixels = np.asarray(source.convert("RGBA").resize((16, 16)), dtype=np.float32)
            mask = np.sqrt(pixels[:, :, 3:4] / 255)
            rgb = pixels[:, :, :3] * mask
            if np.linalg.norm(rgb) > 0:
                icons.append((api, rgb, mask))
        if not icons:
            raise ValueError("no usable official item icons in catalog")
        self.names = tuple(api for api, _, _ in icons)
        self.masks = np.stack([mask for _, _, mask in icons])
        features = np.stack([rgb.reshape(-1) for _, rgb, _ in icons])
        self.templates = features / np.linalg.norm(features, axis=1)[:, None]

    def match(self, bgr) -> str | None:
        import cv2
        rgb = cv2.cvtColor(cv2.resize(bgr, (16, 16)), cv2.COLOR_BGR2RGB)
        features = (rgb * self.masks).reshape(len(self.names), -1)
        norm = np.linalg.norm(features, axis=1)
        scores = (features * self.templates).sum(axis=1) / np.maximum(norm, 1e-6)
        order = np.argsort(-scores, kind="stable")[:2]
        first = order[0]
        if scores[first] < self.threshold or (len(order) > 1 and scores[first] - scores[order[1]] < self.margin):
            return None
        return self.names[first]
