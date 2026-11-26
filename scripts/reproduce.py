"""Phase 1 : reproduire PatchCore vanilla (AUROC image et pixel, AU-PRO).

GO/NO-GO 1 : AUROC image a +/- 0.01 des valeurs publiees.

Exemple :
    python scripts/reproduce.py --categories bottle carpet hazelnut \
        --coreset 0.10 --ref bottle=1.000 carpet=0.987 hazelnut=1.000
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from _common import (
    add_common,
    build_config,
    print_setup,
    run_metadata,
    save_csv,
    save_json,
    set_seed,
)

from lightshift.data import load_images, load_masks, split_category
from lightshift.metrics import au_pro, pixel_auroc, ranking_metrics
from lightshift.patchcore import PatchCore

REFERENCE = {"bottle": 1.000, "carpet": 0.987, "hazelnut": 1.000}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    ap.add_argument("--ref", nargs="*", default=[], help="valeurs publiees, ex. bottle=1.0")
    args = ap.parse_args()

    cfg = build_config(args)
    set_seed(cfg["seed"])
    print_setup(cfg)

    ref = dict(REFERENCE)
    ref.update({k: float(v) for k, v in (item.split("=") for item in args.ref)})

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    rows = []

    for category in data_cfg["categories"]:
        # Reproduction pure : tout le train sert a la banque, pas de holdout.
        d = split_category(
            data_cfg["root"],
            category,
            holdout_frac=0.0,
            holdout_max=0,
            seed=cfg["seed"],
            max_test=data_cfg["max_test"],
            stratify_test=data_cfg["stratify_test"],
        )
        train = load_images(d["train"], data_cfg["image_size"], data_cfg["resize"])
        test = load_images(d["test"], data_cfg["image_size"], data_cfg["resize"])

        model = PatchCore(
            device=cfg["_device"],
            pretrained=model_cfg["pretrained"],
            layers=model_cfg["layers"],
            seed=cfg["seed"],
            score_mode=model_cfg["score_mode"],
        )

        t0 = time.perf_counter()
        model.fit(train, ratio=model_cfg["coreset_ratio"], batch_size=model_cfg["batch_size"])
        fit_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        scores, maps = model.score(
            test, batch_size=model_cfg["batch_size"], return_maps=True
        )
        score_seconds = time.perf_counter() - t0

        ranking = ranking_metrics(scores, d["labels"])
        row = {
            "category": category,
            "image_auroc": ranking["auroc"],
            "image_ap": ranking["ap"],
            "n_train": len(d["train"]),
            "n_test": len(d["test"]),
            "n_normal": int((d["labels"] == 0).sum()),
            "n_defect": int((d["labels"] == 1).sum()),
            "bank_size": model.bank_size,
            "fit_seconds": fit_seconds,
            "score_seconds": score_seconds,
            "score_mode": model.score_mode,
            "seed": cfg["seed"],
        }

        if cfg["evaluation"].get("pixel_metrics", True):
            masks = load_masks(d["masks"], data_cfg["image_size"], data_cfg["resize"])
            row["pixel_auroc"] = pixel_auroc(maps, masks, per_image=False)
            row["pixel_auroc_per_image"] = pixel_auroc(maps, masks, per_image=True)
            row["au_pro"] = au_pro(
                maps, masks, fpr_limit=cfg["evaluation"].get("fpr_limit", 0.3)
            )

        if category in ref:
            row["ref_auroc"] = ref[category]
            row["delta"] = row["image_auroc"] - ref[category]
            row["GO"] = abs(row["delta"]) <= 0.01

        rows.append(row)
        print(
            f"{category:12s} AUROC {row['image_auroc']:.4f} "
            f"(ref {ref.get(category, float('nan')):.3f}) "
            f"pixel {row.get('pixel_auroc', float('nan')):.4f} "
            f"AU-PRO {row.get('au_pro', float('nan')):.4f} "
            f"banque {row['bank_size']}"
        )

    df = pd.DataFrame(rows)
    print("\n" + df.round(4).to_string(index=False))
    print(f"\nMoyenne image AUROC : {df['image_auroc'].mean():.4f}")

    if "GO" in df.columns:
        n_go = int(df["GO"].sum())
        print(f"GO/NO-GO 1 : {n_go}/{len(df)} categories a +/- 0.01 -> "
              f"{'GO' if n_go == len(df) else 'NO-GO'}")

    save_csv(df, cfg, args.out or "phase1_vanilla.csv")
    save_json(
        {
            "phase": "1_reproduction",
            "metadata": run_metadata(cfg, "reproduce.py"),
            "rows": df.to_dict(orient="records"),
            "go": bool(df["GO"].all()) if "GO" in df.columns else None,
        },
        cfg,
        "phase1_vanilla.json",
    )


if __name__ == "__main__":
    main()
