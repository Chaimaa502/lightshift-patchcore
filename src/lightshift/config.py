"""Chargement de la configuration YAML, avec des valeurs par defaut explicites.

Regle du projet : aucun parametre cache dans le code. Toute valeur qui influence
un resultat doit etre lisible ici (ou dans `configs/default.yaml`).
"""

from copy import deepcopy
from pathlib import Path

import yaml

# src/lightshift/config.py -> parents[2] = racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "seed": 0,
    "data": {
        "root": "data/mvtec_ad",
        "categories": ["bottle", "carpet", "hazelnut"],
        "image_size": 224,
        "resize": 256,
        # Pool de normales cibles (B2/B3), strictement hors banque et hors test.
        # 0.35 x 209 = 73 images pour bottle : assez pour n_align + n_cal = 70.
        "holdout_frac": 0.35,
        "holdout_max": 100,
        "max_test": None,
        "stratify_test": True,
    },
    "model": {
        "backbone": "wide_resnet50_2",
        "pretrained": True,
        "layers": ["layer2", "layer3"],
        "coreset_ratio": 0.10,
        "device": "auto",
        "batch_size": 16,
        "score_mode": "max",  # max | reweight (PatchCore paper)
        # B1 : augmentations photometriques pour la banque invariante
        "b1_copies": 1,
        "b1_levels": [1, 2],
    },
    "shifts": {
        "names": ["gamma", "brightness", "contrast", "color_temp", "shading"],
        "levels": [1, 2, 3, 4],
    },
    "corruptions": {
        # QR6 : decalages NON photometriques (limites de la methode).
        "names": [
            "gaussian_blur",
            "motion_blur",
            "gaussian_noise",
            "jpeg",
            "perspective",
            "occlusion",
            "low_res",
        ],
        "levels": [1, 2, 3],
    },
    "conformal": {
        "alpha": 0.05,   # FPR vise
        "n_cal": 50,     # images normales cibles pour B3
        "n_align": 20,   # images normales cibles pour B2 (adabn / coral)
        "allow_overlap": False,  # True = B2 et B3 partagent des images (a documenter)
    },
    "evaluation": {
        "seeds": [0, 1, 2],
        "bootstrap": 1000,
        "fpr_limit": 0.3,   # limite d'integration de l'AU-PRO
        "pixel_metrics": True,
    },
    "api": {
        "artifacts_dir": "artifacts",
        "default_category": "bottle",
    },
    "tracking": {
        "mlflow": False,
        "experiment": "lightshift-patchcore",
    },
    "results_dir": "results",
}


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None) -> dict:
    """Charge le YAML au-dessus des valeurs par defaut.

    Le chemin de `data.root` est resolu relativement a la racine du projet
    s'il est relatif.
    """
    cfg = deepcopy(DEFAULTS)
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})

    root = Path(cfg["data"]["root"]).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    cfg["data"]["root"] = str(root.resolve())
    return cfg


def save_config(cfg: dict, path: str | Path) -> Path:
    """Ecrit la config effective (sans les clefs internes `_...`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, sort_keys=False, allow_unicode=True)
    return path


def resolve_device(name: str = "auto") -> str:
    """'auto' -> cuda si disponible, sinon cpu."""
    if name != "auto":
        return name
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
