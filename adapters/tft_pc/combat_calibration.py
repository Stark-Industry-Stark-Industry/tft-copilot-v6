"""Evaluate season-matched A/C baselines and apply exported residual heads."""
from math import exp, log
from pathlib import Path

from core.combat import Backend, CombatBoard, CombatEstimate, CombatPair
from core.dsl.season import BASE_STAGE_DAMAGE


def feature_vector(pair, estimate, stage):
    p = min(1 - 1e-5, max(1e-5, estimate.win_probability))
    damage = estimate.expected_hp_loss
    if damage is None:
        damage = (1 - p) * (BASE_STAGE_DAMAGE[min(max(stage, 1), len(BASE_STAGE_DAMAGE)) - 1]
                            + len(pair.b.units) * .45)
    return (log(p / (1 - p)), damage, float(stage), float(len(pair.a.units) - len(pair.b.units)),
            float(sum(unit.stars for unit in pair.a.units.values()) - sum(unit.stars for unit in pair.b.units.values())),
            float(sum(len(unit.items) for unit in pair.a.units.values()) -
                  sum(len(unit.items) for unit in pair.b.units.values())))


class BaselineProvider:
    def __init__(self, set_number, backends):
        self.set_number = set_number
        self.backends = backends

    def features(self, row, backend):
        if row.get("set_number") not in {None, self.set_number}:
            raise ValueError("combat evidence has a different season from the configured baseline")
        a = CombatBoard(set_number=self.set_number, level=row.get("level_a") or max(1, min(15, len(row["board_a"]))),
                        units=row["board_a"])
        b = CombatBoard(set_number=self.set_number, level=row.get("level_b") or max(1, min(15, len(row["board_b"]))),
                        units=row["board_b"])
        pair = CombatPair(a=a, b=b)
        estimate, = self.backends[backend].evaluate_batch((pair,))
        return feature_vector(pair, estimate, row["stage"])


class CalibrationHead:
    def __init__(self, model, backend, *, real_only=False):
        import numpy as np
        import onnxruntime as ort

        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.metadata = self.session.get_modelmeta().custom_metadata_map
        if self.metadata.get("backend") != backend or self.metadata.get("feature_schema") != "raw-logit-hp-loss-v1":
            raise ValueError("calibration head belongs to a different combat contract")
        if real_only and self.metadata.get("source") in {"dummy", "simulated"}:
            raise ValueError("smoke-test calibration heads cannot score live evidence")

    def predict(self, features):
        values = self.np.asarray(features, dtype=self.np.float32)
        if values.ndim != 2 or values.shape[1] != int(self.metadata["features"]) or not self.np.isfinite(values).all():
            raise ValueError("calibration features must match the model feature contract")
        output, = self.session.run(None, {"input": values})
        return output


class CalibratedCombat:
    def __init__(self, baseline, backend: Backend, model: Path, stage: int):
        self.baseline, self.backend, self.stage = baseline, backend, stage
        self.head = CalibrationHead(model, backend.value, real_only=True)

    def evaluate_batch(self, pairs):
        if not pairs:
            return ()
        estimates = self.baseline.evaluate_batch(pairs)
        features = [feature_vector(pair, raw, self.stage) for pair, raw in zip(pairs, estimates, strict=True)]
        output = self.head.predict(features)
        return tuple(CombatEstimate(backend=self.backend, win_probability=1 / (1 + exp(-min(40, max(-40, float(win))))),
                                    expected_hp_loss=float(hp)) for win, hp in output)


def load_providers(catalog_path: Path, *, combatnet=None, goat_source=None, rules=None, goat_raw=None):
    import json
    from .combat_catalog import load_symbolic_backend

    set_number = json.loads(catalog_path.read_bytes())["set_number"]
    backends = {}
    try:
        backends["C"] = load_symbolic_backend(catalog_path)
    except ValueError as error:
        if "contains no champion combat stats" not in str(error):
            raise
    if combatnet is not None:
        if set_number != 18 or not all((goat_source, rules, goat_raw)):
            raise ValueError("this CombatNet feature encoder requires the pinned Set 18 inputs")
        import sys
        from .goat_bridge import GoatBridge, GoatCombatFeatures
        from .combat_onnx import OnnxCombatNet

        sys.path.insert(0, str(goat_source))
        bridge = GoatBridge(rules, catalog_path, goat_raw)
        model = OnnxCombatNet(combatnet, GoatCombatFeatures(bridge))
        if model.weights == "untrained":
            raise ValueError("real calibration requires a trained base CombatNet")
        backends["A"] = model
    provider = BaselineProvider(set_number, backends)
    return {key: lambda row, backend=key: provider.features(row, backend) for key in backends}
