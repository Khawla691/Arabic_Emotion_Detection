import json
from pathlib import Path
from typing import Any, Dict, Tuple

WEB_APP_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = WEB_APP_DIR / "metriques_info.json"
FALLBACK_METRICS_PATH = WEB_APP_DIR.parent / "models" / "metriques_info.json"


def load_metrics_info(metrics_path: Path = METRICS_PATH) -> Dict[str, Any]:
    """Charge le fichier central metriques_info.json (web_app/ ou models/)."""
    target = metrics_path if metrics_path.exists() else FALLBACK_METRICS_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"Fichier de métriques introuvable : {metrics_path}. "
            "Veuillez placer metriques_info.json dans le dossier web_app/ ou models/."
        )
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def get_macro_precision_recall(
    model_metrics: Dict[str, Any],
    classes_key: str,
) -> Tuple[float, float]:
    """Lit moyennes.macro si présent dans le JSON, sinon calcule la moyenne par classe."""
    macro = model_metrics.get("moyennes", {}).get("macro", {})
    if "precision" in macro and ("recall" in macro or "rappel" in macro):
        prec = float(macro["precision"])
        rec = float(macro.get("recall", macro.get("rappel")))
        return prec, rec

    classes = model_metrics.get(classes_key, {})
    if not classes:
        return 0.0, 0.0
    precisions = [float(item["precision"]) for item in classes.values()]
    recalls = [float(item["recall"]) for item in classes.values()]
    return sum(precisions) / len(precisions), sum(recalls) / len(recalls)
