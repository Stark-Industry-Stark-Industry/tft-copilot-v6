import importlib
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "package",
    [
        "core",
        "core.schema",
        "core.dsl",
        "core.belief",
        "core.combat",
        "core.planner",
        "core.interface",
        "adapters",
        "adapters.tft_pc",
        "adapters.jcc_mobile",
        "pipelines",
    ],
)
def test_package_is_importable(package):
    assert importlib.import_module(package).__name__ == package


def test_step0_documents_share_the_project_root():
    root = Path(__file__).resolve().parents[1]
    for name in ("AGENTS.md", "TFT_Neuro_Symbolic_Copilot_Master_Plan.md", "pyproject.toml"):
        assert (root / name).is_file()
