"""Project calibrated health-bar anchors onto a staggered TFT board."""
import argparse
from dataclasses import dataclass
from itertools import pairwise
import json
from math import hypot, isfinite
from pathlib import Path

import numpy as np


Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class BoardGeometry:
    matrix: np.ndarray
    row_offsets: tuple[float, ...]
    bench_centers: tuple[Point, ...]
    bench_offset: float
    radius: float

    @classmethod
    def calibrate(cls, corners, row_offsets, bench_centers, bench_offset, radius=.024):
        points = tuple(tuple(map(float, point)) for point in corners)
        bench = tuple(tuple(map(float, point)) for point in bench_centers)
        offsets = tuple(map(float, row_offsets))
        if len(points) != 4 or len(bench) != 9 or len(offsets) != 4:
            raise ValueError("four board corners and offsets and nine bench centers are required")
        if any(len(point) != 2 or not all(isfinite(x) and 0 <= x <= 1 for x in point)
               for point in (*points, *bench)):
            raise ValueError("coordinates must be normalized to the full game frame")
        if not all(0 < value < .25 for value in (*offsets, bench_offset, radius)):
            raise ValueError("health bar offsets and matching radius must be positive frame ratios")
        polygon = (*points, points[0], points[1])
        vectors = np.diff(np.asarray(polygon), axis=0)
        cross = [a[0] * b[1] - a[1] * b[0] for a, b in pairwise(vectors)]
        if not (all(x > 1e-5 for x in cross) or all(x < -1e-5 for x in cross)):
            raise ValueError("corners must form a convex quadrilateral, in row order")
        if not all(a[0] < b[0] for a, b in pairwise(bench)):
            raise ValueError("bench centers must be distinct and ordered left to right")
        if points[0][0] >= points[1][0] or points[3][0] >= points[2][0]:
            raise ValueError("row corners must be ordered left to right")
        # Corners are cell centers 0,0; 0,6; 3,6; 3,0. Odd rows are shifted half a cell.
        equations, right = [], []
        for (x, y), (u, v) in zip(((0, 0), (6, 0), (6.5, 3), (.5, 3)), points, strict=True):
            equations.extend(([x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]))
            right.extend((u, v))
        try:
            matrix = np.append(np.linalg.solve(equations, right), 1.).reshape(3, 3)
        except np.linalg.LinAlgError as error:
            raise ValueError("board perspective cannot be determined") from error
        return cls(matrix, offsets, bench, float(bench_offset), float(radius))

    @classmethod
    def load(cls, path: Path):
        return cls.calibrate(**json.loads(path.read_bytes()))

    def _center(self, row, col) -> Point:
        x, y, scale = self.matrix @ (col + .5 * (row % 2), row, 1)
        return float(x / scale), float(y / scale)

    def anchor_centers(self) -> dict[str, Point]:
        points = {}
        for row in range(4):
            for col in range(7):
                x, y = self._center(row, col)
                points[f"{row},{col}"] = x, y - self.row_offsets[row]
        points.update({f"bench:{i}": (x, y - self.bench_offset) for i, (x, y) in enumerate(self.bench_centers)})
        return points

    def locate(self, anchors: list[Point]) -> dict[str, int]:
        if not anchors:
            return {}
        from scipy.optimize import linear_sum_assignment
        cells = self.anchor_centers()
        costs = np.asarray([[hypot(x - a, y - b) for a, b in cells.values()] for x, y in anchors])
        choices = np.concatenate((costs, np.full((len(anchors), len(anchors)), self.radius)), axis=1)
        rows, columns = linear_sum_assignment(choices)
        keys = tuple(cells)
        return {keys[cell]: int(i) for i, cell in zip(rows, columns, strict=True)
                if cell < len(keys) and choices[i, cell] < self.radius}


def measure_frame(image_path: Path) -> dict:
    """Read one real frame and collect feet and health bar centers with mouse clicks."""
    import cv2
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"unable to read calibration frame {image_path}")
    height, width = image.shape[:2]
    ratio = min(1., 1500 / width, 850 / height)
    display = cv2.resize(image, (round(width * ratio), round(height * ratio)))
    display_h, display_w = display.shape[:2]
    instructions = [f"Board feet: {name}" for name in ("0,0", "0,6", "3,6", "3,0")]
    instructions += [f"Bench feet: slot {index + 1}" for index in range(9)]
    for row in range(4):
        instructions.extend((f"Row {row}: sample feet", f"Row {row}: sample health bar"))
    instructions.append("Bench slot 1: health bar")
    samples = []
    title = "TFT board calibration"

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(samples) < len(instructions):
            samples.append((x / display_w, y / display_h))

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    try:
        while len(samples) < len(instructions):
            canvas = display.copy()
            cv2.rectangle(canvas, (0, 0), (display_w, 42), (24, 24, 24), -1)
            cv2.putText(canvas, f"{len(samples)+1}/{len(instructions)} {instructions[len(samples)]}     Backspace: undo    Esc: quit",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 1, cv2.LINE_AA)
            for x, y in samples:
                cv2.circle(canvas, (round(x * display_w), round(y * display_h)), 3, (20, 250, 220), -1)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(25)
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise InterruptedError("calibration canceled")
            if key == 8 and samples:
                samples.pop()
    finally:
        cv2.destroyAllWindows()
    return {"corners": samples[:4], "bench_centers": samples[4:13],
            "row_offsets": [samples[13 + 2 * row][1] - samples[14 + 2 * row][1] for row in range(4)],
            "bench_offset": samples[4][1] - samples[-1][1], "radius": .024}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config", type=Path, help="JSON with manually measured normalized corners")
    inputs.add_argument("--image", type=Path, help="Real frame used for interactive calibration")
    parser.add_argument("--output", type=Path, help="Save interactive calibration JSON")
    parser.add_argument("--inspect", type=Path, help="Write all projected anchor positions")
    args = parser.parse_args()
    if args.image:
        if args.output is None:
            parser.error("--image also needs --output")
        calibration = measure_frame(args.image)
        geometry = BoardGeometry.calibrate(**calibration)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    else:
        geometry = BoardGeometry.load(args.config)
    payload = json.dumps(geometry.anchor_centers(), indent=2)
    if args.inspect:
        args.inspect.parent.mkdir(parents=True, exist_ok=True)
        args.inspect.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
