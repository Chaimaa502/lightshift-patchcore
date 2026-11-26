"""B3 : verification de la garantie de couverture (donnees simulees + reelles).

1. Simulation : scores echangeables, on verifie que FPR moyen <= alpha et on
   mesure la variabilite quand n est petit.
2. Reel : sur MVTec, on calibre sur `cal` (normales cibles) et on mesure le FPR
   sur les images normales de test. Attention : ce n'est PAS une garantie
   theorique, car les images de test peuvent ne pas etre echangeables avec la
   calibration (meme eclairage mais lots differents).

Exemple :
    python scripts/conformal_coverage.py --categories bottle carpet hazelnut \
        --coreset 0.10 --max-test 60
"""

from __future__ import annotations

import argparse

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

from lightshift.conformal import conformal_threshold, coverage_simulation, n_min
from lightshift.data import load_images, split_category
from lightshift.patchcore import PatchCore

N_VALUES = [1, 5, 9, 19, 20, 50, 100]
ALPHAS = [0.01, 0.05, 0.10, 0.20]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    ap.add_argument("--trials", type=int, default=2000)
    args = ap.parse_args()

    cfg = build_config(args)
    set_seed(cfg["seed"])
    print_setup(cfg)

    rows = []
    for alpha in ALPHAS:
        for n in N_VALUES:
            result = coverage_simulation(
                n=n,
                alpha=alpha,
                trials=args.trials,
                seed=cfg["seed"],
            )
            result["source"] = "simulation"
            result["distribution"] = "lognormal"
            rows.append(result)
            print(
                f"alpha {alpha:.2f} n {n:3d} -> FPR moyen {result['fpr_mean']:.4f} "
                f"(q95 {result['fpr_q95']:.4f}, garantie {result['guarantee']})"
            )

    # --- verification sur donnees reelles -------------------------------
    data_cfg, model_cfg = cfg["data"], cfg["model"]
    alpha = cfg["conformal"]["alpha"]

    for category in data_cfg["categories"]:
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
        test = load_images(d["test"], data_cfg["image_size"], data_cfg["resize"])

        model = PatchCore(
            device=cfg["_device"],
            pretrained=model_cfg["pretrained"],
            layers=model_cfg["layers"],
            seed=cfg["seed"],
            score_mode=model_cfg["score_mode"],
        ).fit(train, ratio=model_cfg["coreset_ratio"], batch_size=model_cfg["batch_size"])

        cal_scores = model.score(cal, batch_size=model_cfg["batch_size"])
        test_scores = model.score(test, batch_size=model_cfg["batch_size"])
        normal = d["labels"] == 0
        threshold = conformal_threshold(cal_scores, alpha)
        fpr = float((test_scores[normal] > threshold).mean()) if normal.any() else float("nan")

        rows.append(
            {
                "source": "real",
                "category": category,
                "alpha": alpha,
                "n": len(cal),
                "n_min": n_min(alpha),
                "guarantee": len(cal) >= n_min(alpha),
                "threshold": threshold,
                "fpr_mean": fpr,
                "fpr_std": float("nan"),
                "fpr_q95": float("nan"),
                "fpr_max": float("nan"),
                "coverage_ok": bool(fpr <= alpha + 0.01) if fpr == fpr else False,
                "distribution": "mvtec",
            }
        )
        print(
            f"[{category}] calibration n={len(cal)} -> FPR sur normaux de test = {fpr:.3f} "
            f"(alpha {alpha}, garantie {len(cal) >= n_min(alpha)})"
        )

    df = pd.DataFrame(rows)
    save_csv(df, cfg, args.out or "conformal_coverage.csv")
    save_json(
        {
            "phase": "b3_coverage",
            "metadata": run_metadata(cfg, "conformal_coverage.py"),
            "rows": df.to_dict(orient="records"),
        },
        cfg,
        "conformal_coverage.json",
    )


if __name__ == "__main__":
    main()
