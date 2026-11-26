"""Phase 2 (pilote) : mesurer la degradation de PatchCore sous decalage d'eclairage.

QR1 : la derive des statistiques de canal est-elle correlee a la chute de performance ?
QR2 : la chute vient-elle du ranking (AUROC) ou de la calibration (F1 / FPR) ?

Exemple :
    python scripts/pilot.py --categories bottle carpet hazelnut \
        --coreset 0.01 --max-test 60 --shifts gamma contrast --levels 2 4
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _common import (
    add_common,
    build_config,
    conditions,
    print_setup,
    run_metadata,
    save_csv,
    save_json,
    set_seed,
)

from lightshift.conformal import conformal_threshold, has_guarantee, n_min
from lightshift.data import load_images, load_masks, split_category
from lightshift.metrics import (
    au_pro,
    bootstrap_image_metric,
    image_metrics,
    oracle_f1,
    pixel_auroc,
    spearman_with_ci,
)
from lightshift.patchcore import PatchCore, drift
from lightshift.shifts import apply_shift, shift_family


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    args = ap.parse_args()

    cfg = build_config(args)
    set_seed(cfg["seed"])
    print_setup(cfg)

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    alpha = cfg["conformal"]["alpha"]
    n_boot = cfg["evaluation"].get("bootstrap", 1000)
    pixel = cfg["evaluation"].get("pixel_metrics", True)

    if not has_guarantee(cfg["conformal"]["n_cal"], alpha):
        print(
            f"ATTENTION : n_cal={cfg['conformal']['n_cal']} < {n_min(alpha)} "
            f"-> pas de garantie conforme pour alpha={alpha}"
        )

    rows = []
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
        if not d["cal"]:
            raise RuntimeError(
                "Pas d'images de calibration : augmenter holdout_frac / holdout_max."
            )

        train = load_images(d["train"], data_cfg["image_size"], data_cfg["resize"])
        cal = load_images(d["cal"], data_cfg["image_size"], data_cfg["resize"])
        test = load_images(d["test"], data_cfg["image_size"], data_cfg["resize"])
        masks = (
            load_masks(d["masks"], data_cfg["image_size"], data_cfg["resize"])
            if pixel
            else None
        )

        model = PatchCore(
            device=cfg["_device"],
            pretrained=model_cfg["pretrained"],
            layers=model_cfg["layers"],
            seed=cfg["seed"],
            score_mode=model_cfg["score_mode"],
        ).fit(train, ratio=model_cfg["coreset_ratio"], batch_size=model_cfg["batch_size"])

        # Seuil de reference, choisi une seule fois sur les normales mises de cote.
        thr_src = conformal_threshold(
            model.score(cal, batch_size=model_cfg["batch_size"]), alpha
        )

        for shift, level in conditions(cfg):
            test_shifted = apply_shift(test, shift, level, seed=cfg["seed"])
            if pixel:
                scores, maps = model.score(
                    test_shifted, batch_size=model_cfg["batch_size"], return_maps=True
                )
            else:
                scores, maps = model.score(test_shifted, batch_size=model_cfg["batch_size"]), None

            metrics = image_metrics(scores, d["labels"], thr_src)
            cal_shifted = apply_shift(cal, shift, level, seed=cfg["seed"])
            channel_drift = drift(model.src, model.channel_stats(cal_shifted))

            row = {
                "category": category,
                "shift_name": shift,
                "family": shift_family(shift),
                "level": level,
                "auroc": metrics["auroc"],
                "ap": metrics["ap"],
                "f1_src": metrics["f1"],
                "fpr_src": metrics["fpr"],
                "precision_src": metrics["precision"],
                "recall_src": metrics["recall"],
                "f1_oracle": oracle_f1(scores, d["labels"]),
                "threshold_src": thr_src,
                "n_test": len(d["test"]),
                "n_normal": int((d["labels"] == 0).sum()),
                "n_defect": int((d["labels"] == 1).sum()),
                "bank_size": model.bank_size,
                "seed": cfg["seed"],
            }

            for name, value in channel_drift.items():
                row[f"drift_{name}"] = value

            for metric_name, column in (("auroc", "auroc"), ("f1", "f1_src"), ("fpr", "fpr_src")):
                lo, hi = bootstrap_image_metric(
                    scores, d["labels"], thr_src, metric=metric_name, n_boot=n_boot, seed=cfg["seed"]
                )
                row[f"{column}_lo"] = lo
                row[f"{column}_hi"] = hi

            if pixel and maps is not None:
                row["pixel_auroc"] = pixel_auroc(maps, masks, per_image=False)
                row["pixel_auroc_per_image"] = pixel_auroc(maps, masks, per_image=True)
                row["au_pro"] = au_pro(
                    maps, masks, fpr_limit=cfg["evaluation"].get("fpr_limit", 0.3)
                )

            rows.append(row)
            print(
                f"{category:12s} {shift:10s} niv {level}  AUROC {metrics['auroc']:.3f}  "
                f"F1@src {metrics['f1']:.3f}  FPR@src {metrics['fpr']:.3f}  "
                f"F1 oracle {row['f1_oracle']:.3f}  "
                f"derive l2/l3 {channel_drift.get('layer2', float('nan')):.2f}/"
                f"{channel_drift.get('layer3', float('nan')):.2f}"
            )

    df = pd.DataFrame(rows)
    save_csv(df, cfg, args.out or "phase2_pilot.csv")

    # ------------------------------------------------------------------
    # Resume QR1 / QR2
    # ------------------------------------------------------------------
    cols = ["auroc", "ap", "f1_src", "f1_oracle", "fpr_src", "drift_layer2", "drift_layer3"]
    cols = [c for c in cols if c in df.columns]
    print("\n=== Moyenne sur les categories, par decalage et severite ===")
    print(df.groupby(["shift_name", "level"])[cols].mean().round(3).to_string())

    base = df[df.shift_name == "none"]
    shifted = df[df.shift_name != "none"]

    qr2 = {}
    for column in ["auroc", "f1_src", "f1_oracle"]:
        base_mean = float(base[column].mean())
        shift_mean = float(shifted[column].mean())
        qr2[column] = {"reference": base_mean, "shifted": shift_mean, "drop": base_mean - shift_mean}
    qr2["fpr_src"] = {
        "reference": float(base.fpr_src.mean()),
        "shifted": float(shifted.fpr_src.mean()),
        "alpha": alpha,
        "gap": float(shifted.fpr_src.mean() - alpha),
    }

    print(f"\n=== QR2 : ranking vs calibration (alpha vise = {alpha}) ===")
    for column in ["auroc", "f1_src", "f1_oracle"]:
        print(
            f"{column:10s} reference {qr2[column]['reference']:.3f} -> decale "
            f"{qr2[column]['shifted']:.3f}  (chute {qr2[column]['drop']:+.3f})"
        )
    print(
        f"FPR au seuil source : reference {qr2['fpr_src']['reference']:.3f} -> "
        f"decale {qr2['fpr_src']['shifted']:.3f} (alpha = {alpha})"
    )

    qr1 = {}
    print("\n=== QR1 : correlation de Spearman (derive des statistiques vs performance) ===")
    for layer in model_cfg["layers"]:
        drift_col = f"drift_{layer}"
        if drift_col not in shifted.columns:
            continue
        qr1[layer] = {}
        for target in ["auroc", "f1_src", "f1_oracle", "pixel_auroc", "au_pro"]:
            if target not in shifted.columns:
                continue
            result = spearman_with_ci(
                shifted[drift_col], shifted[target], n_boot=n_boot, seed=cfg["seed"]
            )
            qr1[layer][target] = result
            print(
                f"derive {layer} vs {target:9s} : rho = {result['rho']:+.3f} "
                f"[{result['lo']:+.3f}, {result['hi']:+.3f}]  (p = {result['p_value']:.3g})"
            )

    # Decision lisible (pas une conclusion automatique).
    auroc_drop = qr2["auroc"]["drop"]
    oracle_drop = qr2["f1_oracle"]["drop"]
    src_drop = qr2["f1_src"]["drop"]
    fpr_shift = qr2["fpr_src"]["shifted"]
    calibration_dominant = (
        (fpr_shift > alpha + 0.15)
        and (auroc_drop < 0.08)
        and (oracle_drop < 0.08)
        and (src_drop > 0.10)
    )
    ranking_dominant = (auroc_drop >= 0.08) or (oracle_drop >= 0.08)
    decision = (
        "calibration_dominant"
        if calibration_dominant
        else "ranking_dominant"
        if ranking_dominant
        else "mixed_or_weak"
    )
    print(
        "\nLecture : "
        + {
            "calibration_dominant": "la derive est surtout une mauvaise calibration -> B3 prioritaire.",
            "ranking_dominant": "le ranking se degrade aussi -> B2 necessaire, B3 seul ne suffira pas.",
            "mixed_or_weak": "degradation faible ou mixte -> durcir les decalages / choisir des categories sensibles.",
        }[decision]
    )

    summary = {
        "phase": "2_pilot",
        "metadata": run_metadata(cfg, "pilot.py"),
        "qr2": qr2,
        "qr1_spearman": qr1,
        "decision": decision,
        "n_rows": len(df),
    }
    save_json(summary, cfg, "phase2_pilot.json")


if __name__ == "__main__":
    main()
