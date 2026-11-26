"""Construit un artefact deployable pour l'API / la demo.

Un artefact contient :
  - detector.pt      : banque memoire + statistiques source (PatchCore) ;
  - calibration.pt   : seuil source (B3 cible est calibre a la demande) ;
  - metadata.json    : categorie, couches, taille d'image, licence, commit ;
  - samples/         : quelques images pour la demo (optionnel).

Exemple :
    python scripts/build_artifact.py --category bottle --coreset 0.10
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from _common import (
    add_common,
    build_config,
    git_commit,
    now_iso,
    print_setup,
    set_seed,
)

from lightshift.conformal import conformal_threshold
from lightshift.data import list_images, load_images, split_category
from lightshift.patchcore import PatchCore
from lightshift.pipeline import LightShiftDetector


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    ap.add_argument("--category", default=None, help="categorie a deployer (defaut: 1re)")
    ap.add_argument("--out-dir", default=None, help="dossier artefact (defaut: artifacts/<cat>)")
    ap.add_argument("--samples", type=int, default=4, help="nb d'images de demo copiees")
    args = ap.parse_args()

    cfg = build_config(args)
    set_seed(cfg["seed"])
    print_setup(cfg)

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    category = args.category or data_cfg["categories"][0]
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg["_root"]) / "artifacts" / category
    out_dir.mkdir(parents=True, exist_ok=True)

    d = split_category(
        data_cfg["root"],
        category,
        holdout_frac=data_cfg["holdout_frac"],
        holdout_max=data_cfg["holdout_max"],
        seed=cfg["seed"],
        max_test=data_cfg["max_test"],
        stratify_test=data_cfg["stratify_test"],
    )
    train = load_images(d["train"], data_cfg["image_size"], data_cfg["resize"])
    cal = load_images(d["cal"], data_cfg["image_size"], data_cfg["resize"])

    model = PatchCore(
        device=cfg["_device"],
        pretrained=model_cfg["pretrained"],
        layers=model_cfg["layers"],
        seed=cfg["seed"],
        score_mode=model_cfg["score_mode"],
    ).fit(train, ratio=model_cfg["coreset_ratio"], batch_size=model_cfg["batch_size"])

    detector = LightShiftDetector(model=model)
    detector.bank_size = model.bank_size
    detector.source_threshold = conformal_threshold(
        model.score(cal, batch_size=model_cfg["batch_size"]),
        cfg["conformal"]["alpha"],
    )
    detector.metadata = {
        "category": category,
        "created": now_iso(),
        "git_commit": git_commit(),
        "layers": model.layers,
        "image_size": data_cfg["image_size"],
        "resize": data_cfg["resize"],
        "coreset_ratio": model_cfg["coreset_ratio"],
        "score_mode": model_cfg["score_mode"],
        "bank_size": model.bank_size,
        "alpha": cfg["conformal"]["alpha"],
        "n_cal_reference": len(cal),
        "source_threshold": detector.source_threshold,
        "dataset": "MVTec AD (licence non commerciale)",
        "note": (
            "Les images MVTec AD ne doivent pas etre redistribuees. "
            "Le seuil cible (B3) est calibre a la demande via POST /calibrate."
        ),
    }
    detector.save(out_dir)

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(detector.metadata, f, indent=2, ensure_ascii=False)

    # Echantillons pour la demo (non versionnes, licence MVTec).
    if args.samples > 0:
        sample_dir = out_dir / "samples"
        sample_dir.mkdir(exist_ok=True)
        normals = list_images(Path(data_cfg["root"]) / category / "test" / "good")[: max(1, args.samples // 2)]
        defects = []
        test_dir = Path(data_cfg["root"]) / category / "test"
        for sub in sorted(p for p in test_dir.iterdir() if p.is_dir() and p.name != "good"):
            defects.extend(list_images(sub)[:1])
            if len(defects) >= max(1, args.samples // 2):
                break
        for path in normals:
            shutil.copy2(path, sample_dir / f"normal_{path.name}")
        for path in defects:
            shutil.copy2(path, sample_dir / f"defect_{path.stem}{path.suffix}")

    print(f"\nArtefact pret : {out_dir}")
    print(f"  banque       : {model.bank_size} patchs")
    print(f"  seuil source : {detector.source_threshold:.4f}")
    print(f"  metadonnees  : {out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
