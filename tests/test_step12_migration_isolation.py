import ast
import json
from pathlib import Path

import pytest

from adapters.tft_pc.combat_catalog import catalog_pool_copies
from core.dsl.season import SeasonRules
from core.planner.math import upgrade_probability
from pipelines.migrate_season import migrate, recording_split, validate_season


ROOT = Path(__file__).resolve().parents[1]


def test_no_core_module_depends_on_platform_adapters():
    paths = sorted((ROOT/"core").rglob("*.py"))
    assert len(paths) >= 15
    hits = []
    for path in paths:
        source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(source):
            names = []
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                func = node.func
                if (isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}
                    or isinstance(func, ast.Attribute) and func.attr == "import_module"):
                    names = [node.args[0].value]
            if any(isinstance(name, str) and name.split(".")[0] == "adapters" for name in names):
                hits.append((str(path.relative_to(ROOT)), node.lineno))
    assert not hits


def season_directory(root, number, patch, api, *, cost, tier):
    root.mkdir()
    season = SeasonRules.load(ROOT / "core/dsl/rules/set18-16.23.json")
    rules = season.model_copy(update={"set_number":number, "patch":patch})
    (root / "rules.json").write_text(rules.model_dump_json(), encoding="utf-8")
    row = {"apiName":api, "cost":cost, "tier":tier}
    (root / "catalog.json").write_text(json.dumps({"set_number":number, "champions":{api:row}}), encoding="utf-8")
    return root


def test_two_season_config_dirs_preserve_tier_and_reuse_core(tmp_path):
    previous = season_directory(tmp_path/"set18",18,"16.23","Old",cost=5,tier=5)
    active = season_directory(tmp_path/"set19",19,"16.24","DA_New",cost=7,tier=5)
    for path, api in ((previous,"Old"),(active,"DA_New")):
        rules = SeasonRules.load(path/"rules.json")
        catalog = json.loads((path/"catalog.json").read_bytes())
        assert validate_season(catalog, rules) == {api:5}
        assert catalog_pool_copies(rules, catalog, api) == rules.pool_copies[5]
        assert 0 < upgrade_probability(rules.slot_probability(8,5),3,owned=1) < 1
    with pytest.raises(ValueError, match="different seasons"):
        validate_season(json.loads((active/"catalog.json").read_bytes()), SeasonRules.load(previous/"rules.json"))


def test_migration_plans_all_five_steps_offline(tmp_path):
    docs = season_directory(tmp_path/"static",19,"16.24","DA_New",cost=7,tier=5)
    manifest = tmp_path/"migration.json"
    manifest.write_text(json.dumps({"set_number":19, "rules":str(docs/"rules.json"),
                                    "train_recordings":[{"match_id":"a","video":"train.mp4"}],
                                    "validation_recordings":[{"match_id":"b","video":"holdout.mp4"}],
                                    "vision":"vision.json", "anchors":"anchors.json"}), encoding="utf-8")
    output = tmp_path/"fresh"
    result = migrate(manifest, output, dry_run=True)
    assert len(result["steps"]) == 5 and result["recordings"] == 2
    assert not output.exists()
    with pytest.raises(ValueError, match="disjoint"):
        recording_split([{"match_id":"first", "video":"same.mp4"}], [{"match_id":"second","video":"same.mp4"}])
