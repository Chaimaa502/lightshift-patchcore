"""Utilitaires communs aux scripts (imports, config, CSV, graines, metadonnees)."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lightshift.config import load_config, resolve_device  # noqa: E402
from lightshift.shifts import condition_list  # noqa: E402


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
def add_common(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--data", default=None, help="dossier MVTec AD (contient bottle/, ...)")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--coreset", type=float, default=None, help="ratio du coreset")
    ap.add_argument("--max-test", type=int, default=None, help="limiter le nb d'images de test")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda")
    ap.add_argument("--no-pretrained", action="store_true", help="poids aleatoires (test technique)")
    ap.add_argument("--out", default=None, help="nom du CSV de sortie")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="graines (defaut: config)")
    ap.add_argument("--alpha", type=float, default=None, help="FPR vise pour B3")
    ap.add_argument("--n-cal", type=int, default=None, help="images cibles pour B3")
    ap.add_argument("--n-align", type=int, default=None, help="images cibles pour B2")
    ap.add_argument("--shifts", nargs="+", default=None, help="decalages photometriques")
    ap.add_argument("--levels", nargs="+", type=int, default=None, help="severites")
    ap.add_argument("--corruptions", nargs="+", default=None, help="decalages non photometriques")
    ap.add_argument("--bootstrap", type=int, default=None, help="tirages bootstrap")
    ap.add_argument("--pixel", dest="pixel", action="store_true", default=None)
    ap.add_argument("--no-pixel", dest="pixel", action="store_false")
    ap.add_argument("--allow-overlap", action="store_true", help="B2/B3 peuvent partager des images")
    ap.add_argument("--tag", default=None, help="etiquette libre pour le journal")
    ap.add_argument("--quiet", action="store_true")
    return ap


def build_config(args) -> dict:
    cfg = load_config(args.config)

    if args.data is not None:
        data = Path(args.data).expanduser()
        cfg["data"]["root"] = str(data if data.is_absolute() else (ROOT / data).resolve())
    if args.categories is not None:
        cfg["data"]["categories"] = args.categories
    if args.coreset is not None:
        cfg["model"]["coreset_ratio"] = args.coreset
    if args.max_test is not None:
        cfg["data"]["max_test"] = args.max_test
    if args.device is not None:
        cfg["model"]["device"] = args.device
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False

    if getattr(args, "shifts", None) is not None:
        cfg["shifts"]["names"] = args.shifts
    if getattr(args, "levels", None) is not None:
        cfg["shifts"]["levels"] = args.levels
    if getattr(args, "corruptions", None) is not None:
        cfg["corruptions"]["names"] = args.corruptions
    if getattr(args, "alpha", None) is not None:
        cfg["conformal"]["alpha"] = args.alpha
    if getattr(args, "n_cal", None) is not None:
        cfg["conformal"]["n_cal"] = args.n_cal
    if getattr(args, "n_align", None) is not None:
        cfg["conformal"]["n_align"] = args.n_align
    if getattr(args, "allow_overlap", False):
        cfg["conformal"]["allow_overlap"] = True
    if getattr(args, "bootstrap", None) is not None:
        cfg["evaluation"]["bootstrap"] = args.bootstrap
    if getattr(args, "pixel", None) is not None:
        cfg["evaluation"]["pixel_metrics"] = args.pixel
    if getattr(args, "seeds", None) is not None:
        cfg["evaluation"]["seeds"] = args.seeds

    cfg["_root"] = ROOT
    cfg["_device"] = resolve_device(cfg["model"]["device"])
    cfg["_tag"] = getattr(args, "tag", None)
    return cfg


# ---------------------------------------------------------------------------
# Reproductibilite
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def conditions(cfg: dict) -> list[tuple[str, int]]:
    return condition_list(cfg["shifts"]["names"], cfg["shifts"]["levels"])


def corruption_conditions(cfg: dict) -> list[tuple[str, int]]:
    return [("none", 0)] + [
        (name, level) for name in cfg["corruptions"]["names"] for level in cfg["corruptions"]["levels"]
    ]


def seed_list(cfg: dict) -> list[int]:
    seeds = cfg["evaluation"].get("seeds") or [cfg["seed"]]
    return [int(s) for s in seeds]


# ---------------------------------------------------------------------------
# Sorties
# ---------------------------------------------------------------------------
def _results_dir(cfg: dict) -> Path:
    out_dir = Path(cfg["results_dir"])
    if not out_dir.is_absolute():
        out_dir = Path(cfg["_root"]) / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_csv(df, cfg: dict, name: str) -> Path:
    path = _results_dir(cfg) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n-> resultats enregistres dans {path}")
    return path


def save_json(obj, cfg: dict, name: str) -> Path:
    path = _results_dir(cfg) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    print(f"-> JSON enregistre dans {path}")
    return path


def save_config_snapshot(cfg: dict, name: str = "config_used.yaml") -> Path:
    from lightshift.config import save_config

    return save_config(cfg, _results_dir(cfg) / name)


# ---------------------------------------------------------------------------
# Metadonnees
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def run_metadata(cfg: dict, script: str) -> dict:
    return {
        "script": script,
        "timestamp": now_iso(),
        "git_commit": git_commit(),
        "device": cfg["_device"],
        "categories": cfg["data"]["categories"],
        "coreset_ratio": cfg["model"]["coreset_ratio"],
        "layers": cfg["model"]["layers"],
        "score_mode": cfg["model"]["score_mode"],
        "alpha": cfg["conformal"]["alpha"],
        "n_cal": cfg["conformal"]["n_cal"],
        "n_align": cfg["conformal"]["n_align"],
        "shifts": cfg["shifts"],
        "corruptions": cfg["corruptions"],
        "seeds": seed_list(cfg),
        "tag": cfg.get("_tag"),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def print_setup(cfg: dict) -> None:
    print(f"device     : {cfg['_device']}")
    print(f"donnees    : {cfg['data']['root']}")
    print(f"categories : {', '.join(cfg['data']['categories'])}")
    print(f"coreset    : {cfg['model']['coreset_ratio']}")
    print(f"couches    : {', '.join(cfg['model']['layers'])}")
    print(f"graines    : {seed_list(cfg)}")


# ---------------------------------------------------------------------------
# MLflow (optionnel)
# ---------------------------------------------------------------------------
def log_mlflow(cfg: dict, run_name: str, params: dict, metrics: dict, artifacts: list | None = None) -> bool:
    """Logge si mlflow est installe et cfg['tracking']['mlflow'] est vrai."""
    if not cfg.get("tracking", {}).get("mlflow", False):
        return False
    try:
        import mlflow

        mlflow.set_experiment(cfg["tracking"].get("experiment", "lightshift-patchcore"))
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
            for path in artifacts or []:
                mlflow.log_artifact(str(path))
        return True
    except Exception as exc:  # pragma: no cover - depend de l'environnement
        print(f"[mlflow] ignore : {exc}")
        return False
