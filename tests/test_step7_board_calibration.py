from pathlib import Path
import json

import pytest

from adapters.tft_pc.board_geometry import BoardGeometry
from adapters.tft_pc.board_reconcile import Candidate, CellVotes, StableWindow, reconcile
from core.schema.models import UnitSnapshot


def geometry():
    return BoardGeometry.calibrate(corners=((.28,.62),(.71,.62),(.66,.40),(.34,.40)),
                                   row_offsets=(.075,.070,.068,.060),
                                   bench_centers=tuple((.2 + i * .06,.78) for i in range(9)), bench_offset=.055)


def option(name, weight, stars=1, items=()):
    return Candidate(UnitSnapshot(apiName=name, stars=stars, items=items), weight)


def test_deduplicates_anchors_and_round_trips_all_37_cells():
    geom = geometry()
    mapping = geom.anchor_centers()
    assert len(mapping) == 37
    assert mapping["0,0"] == pytest.approx((.28,.545))
    assert mapping["3,6"] == pytest.approx((.66,.340))
    assert geom.locate(list(mapping.values()) + [(0,0)]) == {k: i for i, k in enumerate(mapping)}
    assert list(geom.locate([mapping["0,0"], mapping["0,0"]])) == ["0,0"]


def test_unordered_perspective_is_rejected():
    with pytest.raises(ValueError, match="convex"):
        BoardGeometry.calibrate(corners=((.2,.2),(.8,.8),(.8,.2),(.2,.8)), row_offsets=(.06,)*4,
                                bench_centers=tuple((.2 + i * .06,.78) for i in range(9)), bench_offset=.055)


def test_votes_require_contiguous_observations_and_accumulate_probability():
    votes = CellVotes(3)
    assert votes.append({"0,0": (option("A", .8), option("B", .2))}) == {}
    assert votes.append({"0,0": (option("B", .55), option("A", .45))}) == {}
    result = votes.append({"0,0": (option("A", .7, 2), option("B", .3))})
    assert result["0,0"][0].unit == UnitSnapshot(apiName="A")
    assert "0,0" in votes.append({})
    assert votes.append({}) == {}


def test_map_uses_unique_trait_membership_bench_and_item_constraints():
    cells = {"0,0": (option("A", .9), option("B", .1)),
             "0,1": (option("A", .8), option("C", .2, items=("item",)),
                     option("C", .17), option("B", .11)),
             "bench:0": (option("D", .99),)}
    traits = {"A": ("X",), "C": ("Y",), "D": ("Y",)}
    result = reconcile(cells, previous={}, traits_by_api=traits, trait_counts={"X": 1, "Y": 1},
                       capacity=2, inventory={"item": 0})
    assert [result[cell].apiName for cell in cells] == ["A", "C", "D"]
    assert result["0,1"].items == ()
    assert reconcile(cells, previous={}, traits_by_api=traits, trait_counts={"X": 2}, capacity=2) is None
    assert reconcile(cells, previous={}, traits_by_api=traits, capacity=1) is None


def test_window_only_fires_once_per_target_and_switch_isolation():
    window = StableWindow()
    assert window.observe(("home", "2-3"), 100, 19) is None
    assert window.observe(("home", "2-3"), 2100, 17) == "early"
    window.mark("early")
    assert window.observe(("home", "2-3"), 2150, 17) is None
    assert window.observe(("home", "2-3"), 21000, 1) == "late"
    assert window.observe(("scout", "a"), 21100, None) is None
    assert window.observe(("scout", "a"), 21200, None) == "scout"
    window.mark("scout")
    assert window.observe(("scout", "b"), 21220, None) is None
    assert window.observe(("scout", "b"), 21370, None) == "scout"


def test_mask_match_uses_existing_real_official_icon():
    import cv2

    from adapters.tft_pc.item_icons import ItemIcons
    root = Path(__file__).resolve().parents[1] / "runs/step1-set19"
    if not (root / "catalog.json").is_file():
        pytest.skip("real Step 1 catalog cache is required")
    items = json.loads((root / "catalog.json").read_bytes())["items"]
    first, *rest = list(items)[:3]
    icons = ItemIcons(root, {name: items[name] for name in (first, *rest)})
    image = cv2.imread(str(root / items[first]["asset"]["path"]))
    assert icons.match(image) == first


def test_holdout_metrics_charge_false_positives_and_unknown_units():
    from pipelines.eval_board_capture import measure
    from core.schema.models import FsmState, GameState

    unit = UnitSnapshot(apiName="A", stars=2, items=("item",))
    actual = GameState(timestamp_ms=3, state_epoch=1, fsm_state=FsmState.PREP_HOME,
                       board={"0,0": unit, "0,1": UnitSnapshot(apiName="B")})
    label = {"board": {"0,0": unit.model_dump(), "0,2": UnitSnapshot(apiName="C").model_dump()},
             "bench": [None] * 9}
    result = measure([(label, actual)])
    assert result["cells"] == 37 and result["occupied_union"] == 3
    assert result["exact_frames"] == 0 and result["identity"] == pytest.approx(1 / 3)
    assert result["all_cells"] == pytest.approx(35 / 37)


def test_emblem_counts_only_on_board_and_never_double_counts_innate_trait():
    cells = {"0,0": (option("A", .9, items=("XEmblem",)),),
             "0,1": (option("B", .8, items=("YEmblem",)), option("C", .95)),
             "bench:0": (option("D", .9, items=("YEmblem",)),)}
    kwargs = {"previous": {}, "traits_by_api": {"A": ("X",)}, "trait_counts": {"X": 1, "Y": 1},
              "emblem_traits": {"XEmblem": ("X",), "YEmblem": ("Y",)}}
    assert reconcile(cells, **kwargs)["0,1"].apiName == "B"
    assert reconcile(cells, inventory={"YEmblem": 1}, **kwargs) is None


def test_early_late_boundary_and_inventory_observer(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from adapters.tft_pc import board_observer

    img = np.empty((100, 100, 3))
    geom = SimpleNamespace(locate=lambda anchors: {"0,0": 0}, row_offsets=(.2,) * 4)
    classifier = SimpleNamespace(rank=lambda crops, top_k: ((("A", .9),),))
    observer = board_observer.BoardObserver(geom, classifier, identities={"A"}, traits_by_api={},
                                           hsv_bounds=(), size=(), item_icons=object())
    assert observer._items(img, (.5, .5)) == ()
    observer.item_icons = None
    assert observer._items(img, (.5, .5)) is None
    monkeypatch.setattr(board_observer, "find_health_anchors", lambda *args: [(0.5, 0.5)])
    seen = []
    def solve(*args, **kwargs):
        seen.append(kwargs["inventory"])
        return {"0,0": UnitSnapshot(apiName="A")}
    monkeypatch.setattr(board_observer, "reconcile", solve)
    for t in (0, 80, 160):
        observer.observe(img, timestamp_ms=t, owner=None, stage="2-3", seconds=2.5, inventory={"a": 0})
    assert seen == [{"a": 0}]
