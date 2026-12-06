"""Score physically verified HUD outcomes with explicitly supplied real heads."""
from adapters.tft_pc.combat_calibration import CalibrationHead, load_providers
from .combat_dataset import hud_combat


def with_residuals(rows, models, *, catalog=None, rules=None, combatnet=None, goat_source=None, goat_raw=None):
    heads = {backend: CalibrationHead(path, backend, real_only=True) for backend, path in models.items()}
    providers = load_providers(catalog, rules=rules, combatnet=combatnet, goat_source=goat_source,
                               goat_raw=goat_raw) if catalog else {}
    for result in hud_combat(rows, source_name="telemetry", passthrough=True):
        if result.get("kind") != "combat":
            yield result
            continue
        for backend, head in heads.items():
            features = result.get("baselines", {}).get(backend)
            if features is None and backend in providers:
                features = providers[backend](result)
            if features is None:
                continue
            (_, loss), = head.predict((features,))
            yield {"backend": backend, "predicted_hp_loss": float(loss),
                   "actual_hp_loss": result["actual_hp_loss"], "match_id": result["match_id"],
                   "stage_round": result["stage_round"]}
