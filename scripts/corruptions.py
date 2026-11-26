"""QR6 : que se passe-t-il sur des decalages NON photometriques ?

Flou, bruit, JPEG, perspective, occlusion, basse resolution. La methode B2/B3
n'est pas censee corriger ces degradations : c'est un test de LIMITE, pas une
promesse. On rapporte les echecs.

Exemple :
    python scripts/corruptions.py --categories bottle carpet \
        --coreset 0.10 --corruptions gaussian_blur gaussian_noise jpeg --levels 1 2 3
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import (
    add_common,
    build_config,
    corruption_conditions,
    print_setup,
    run_metadata,
    save_csv,
    save_json,
    seed_list,
    set_seed,
)

from lightshift.alignment import Aligner
from lightshift.conformal import conformal_threshold
from lightshift.data import load_images, load_masks, split_calibration_pool, split_category
from lightshift.metrics import au_pro, image_metrics, pixel_auroc
from lightshift.patchcore import PatchCore, drift
from lightshift.shifts import apply_shift, shift_family

VARIANTS = {
    "vanilla": ("vanilla", None),
    "B2a+B3": ("vanilla", "adabn"),
    "B2b+B3": ("vanilla", "instance"),
    "B1+B2a+B3": ("B1", "adabn"),
}


def make_aligner(mode, model, images):
    if mode is None:
        return None
    stats = model.channel_stats(images) if mode in ("adabn", "coral") else None
    return Aligner(mode, model.src, stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    args = ap.parse_args()

    cfg = build_config(args)
    print_setup(cfg)

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    alpha = cfg["conformal"]["alpha"]
    n_align = cfg["conformal"]["n_align"]
    n_cal = cfg["conformal"]["n_cal"]
    seeds = seed_list(cfg)
    split_seed = cfg["seed"]
    pixel = cfg["evaluation"].get("pixel_metrics", True)

    base = PatchCore(
        device=cfg["_device"],
        pretrained=model_cfg["pretrained"],
        layers=model_cfg["layers"],
        seed=cfg["seed"],
        score_mode=model_cfg["score_mode"],
    )

    rows = []
    for category in data_cfg["categories"]:
        d = split_category(
            data_cfg["root"],
            category,
            holdout_frac=data_cfg["holdout_frac"],
            holdout_max=data_cfg["holdout_max"],
            seed=split_seed,
            max_test=data_cfg["max_test"],
            stratify_test=data_cfg["stratify_test"],
        )
        train = load_images(d["train"], data_cfg["image_size"], data_cfg["resize"])
        cal = load_images(d["cal"], data_cfg["image_size"], data_cfg["resize"])
        test = load_images(d["test"], data_cfg["image_size"], data_cfg["resize"])
        masks = (
            load_masks(d["masks"], data_cfg["image_size"], data_cfg["resize"])
            if pixel
            else None
        )

        for seed in seeds:
            set_seed(seed)
            vanilla = base.clone(seed=seed).fit(
                train, ratio=model_cfg["coreset_ratio"], batch_size=model_cfg["batch_size"]
            )
            from lightshift.shifts import augment
            import torch

            b1 = base.clone(seed=seed).fit(
                torch.cat(
                    [
                        train,
                        augment(
                            train,
                            copies=model_cfg["b1_copies"],
                            levels=model_cfg["b1_levels"],
                            names=cfg["shifts"]["names"],
                            seed=seed,
                        ),
                    ]
                ),
                bank_size=vanilla.bank_size,
                batch_size=model_cfg["batch_size"],
            )
            models = {"vanilla": vanilla, "B1": b1}

            align_src, calib_src, _ = split_calibration_pool(
                cal, n_align, n_cal, seed=split_seed, allow_overlap=False
            )
            thr_src = {}
            for name, (model_key, mode) in VARIANTS.items():
                model = models[model_key]
                aligner = make_aligner(mode, model, align_src if align_src else None)
                scores = model.score(calib_src, align=aligner, batch_size=model_cfg["batch_size"])
                thr_src[name] = conformal_threshold(scores, alpha)

            for corruption, level in corruption_conditions(cfg):
                test_shifted = apply_shift(test, corruption, level, seed=seed)
                cal_shifted = apply_shift(cal, corruption, level, seed=seed)
                align_imgs, calib_imgs, disjoint = split_calibration_pool(
                    cal_shifted, n_align, n_cal, seed=split_seed, allow_overlap=False
                )
                channel_drift = drift(vanilla.src, vanilla.channel_stats(cal_shifted))

                for name, (model_key, mode) in VARIANTS.items():
                    model = models[model_key]
                    aligner = make_aligner(mode, model, align_imgs if align_imgs else None)

                    if pixel and name in ("vanilla", "B2a+B3"):
                        scores, maps = model.score(
                            test_shifted,
                            align=aligner,
                            batch_size=model_cfg["batch_size"],
                            return_maps=True,
                        )
                    else:
                        scores, maps = model.score(
                            test_shifted, align=aligner, batch_size=model_cfg["batch_size"]
                        ), None

                    if name.endswith("+B3"):
                        cal_scores = model.score(
                            calib_imgs, align=aligner, batch_size=model_cfg["batch_size"]
                        )
                        threshold = conformal_threshold(cal_scores, alpha)
                        kind = "B3"
                    else:
                        threshold = thr_src[name]
                        kind = "source"

                    metrics = image_metrics(scores, d["labels"], threshold)
                    row = {
                        "category": category,
                        "seed": seed,
                        "corruption": corruption,
                        "family": shift_family(corruption),
                        "level": level,
                        "method": name,
                        "threshold_kind": kind,
                        "auroc": metrics["auroc"],
                        "ap": metrics["ap"],
                        "f1": metrics["f1"],
                        "fpr": metrics["fpr"],
                        "fpr_gap": abs(metrics["fpr"] - alpha)
                        if np.isfinite(metrics["fpr"])
                        else np.nan,
                        "threshold": threshold,
                        "n_align": len(align_imgs),
                        "n_cal": len(calib_imgs),
                        "disjoint": bool(disjoint),
                        "bank_size": model.bank_size,
                    }
                    for layer, value in channel_drift.items():
                        row[f"drift_{layer}"] = value
                    if maps is not None:
                        row["pixel_auroc"] = pixel_auroc(maps, masks, per_image=False)
                        row["au_pro"] = au_pro(
                            maps, masks, fpr_limit=cfg["evaluation"].get("fpr_limit", 0.3)
                        )
                    rows.append(row)

                print(f"[{category} seed={seed}] corruption {corruption} niv {level} termine")

    df = pd.DataFrame(rows)
    save_csv(df, cfg, args.out or "corruptions.csv")

    shifted = df[df.corruption != "none"]
    print("\n=== QR6 : moyenne par corruption et methode ===")
    table = (
        shifted.groupby(["corruption", "method"])[["auroc", "f1", "fpr", "fpr_gap"]]
        .mean()
        .round(3)
    )
    print(table.to_string())

    print("\n=== QR6 : degradation relative vs reference (meme methode) ===")
    reference = df[df.corruption == "none"].groupby("method")[["auroc", "f1"]].mean()
    degradation = (
        shifted.groupby("method")[["auroc", "f1"]].mean() - reference
    ).round(3)
    print(degradation.to_string())

    save_json(
        {
            "phase": "6_corruptions",
            "metadata": run_metadata(cfg, "corruptions.py"),
            "table": table.reset_index().to_dict(orient="records"),
            "degradation": degradation.reset_index().to_dict(orient="records"),
            "n_rows": len(df),
        },
        cfg,
        "corruptions.json",
    )


if __name__ == "__main__":
    main()
