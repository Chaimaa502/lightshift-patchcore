"""QR4 : combien d'images normales cibles faut-il pour B2 et B3 ?

Balaye n in {0, 1, 5, 20, 50} (n = nombre d'images cibles non annotees).

  - n = 0 : aucune image cible -> seul B2b (instance) est possible, pas B3 ;
  - n > 0 : B3 est calibre sur n images ; B2a/B2c utilisent min(20, n) images
    d'alignement, disjointes des n images de calibration quand le pool le permet.

Exemple :
    python scripts/n_sweep.py --categories bottle carpet hazelnut \
        --coreset 0.10 --shifts gamma contrast --levels 2 4
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import (
    add_common,
    build_config,
    conditions,
    print_setup,
    run_metadata,
    save_csv,
    save_json,
    seed_list,
    set_seed,
)

from lightshift.alignment import Aligner
from lightshift.conformal import conformal_threshold, has_guarantee
from lightshift.data import load_images, split_calibration_pool, split_category
from lightshift.metrics import image_metrics
from lightshift.patchcore import PatchCore
from lightshift.shifts import apply_shift

N_VALUES = [0, 1, 5, 20, 50]


def make_aligner(mode, model, images):
    if mode is None:
        return None
    stats = model.channel_stats(images) if mode in ("adabn", "coral") else None
    return Aligner(mode, model.src, stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    ap.add_argument("--n-values", nargs="+", type=int, default=N_VALUES)
    args = ap.parse_args()

    cfg = build_config(args)
    print_setup(cfg)

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    alpha = cfg["conformal"]["alpha"]
    seeds = seed_list(cfg)
    split_seed = cfg["seed"]
    max_align = cfg["conformal"]["n_align"]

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

        for seed in seeds:
            set_seed(seed)
            model = base.clone(seed=seed).fit(
                train,
                ratio=model_cfg["coreset_ratio"],
                batch_size=model_cfg["batch_size"],
            )

            for n in args.n_values:
                n_align = 0 if n == 0 else min(max_align, n)
                n_cal = 0 if n == 0 else n
                try:
                    align_src, calib_src, disjoint_src = split_calibration_pool(
                        cal, n_align, n_cal, seed=split_seed, allow_overlap=False
                    )
                except ValueError as exc:
                    print(f"[{category}] n={n} ignore : {exc}")
                    continue

                # Seuil source (reference), avec la meme representation B2.
                thr_src = {}
                if n_cal > 0:
                    for mode in (None, "adabn", "instance", "coral"):
                        aligner = make_aligner(mode, model, align_src if align_src else None)
                        scores = model.score(calib_src, align=aligner, batch_size=model_cfg["batch_size"])
                        thr_src[mode] = conformal_threshold(scores, alpha)
                else:
                    # n=0 : pas de seuil cible ; on garde un seuil source sur tout le pool.
                    scores = model.score(cal, batch_size=model_cfg["batch_size"])
                    thr_src[None] = conformal_threshold(scores, alpha)
                    thr_src["instance"] = thr_src[None]

                if n == 0:
                    methods = {"vanilla": (None, "source"), "B2b": ("instance", "source")}
                else:
                    methods = {
                        "vanilla+B3": (None, "B3"),
                        "B2a+B3": ("adabn", "B3"),
                        "B2b+B3": ("instance", "B3"),
                        "B2c+B3": ("coral", "B3"),
                        "B2a": ("adabn", "source"),
                    }

                for shift, level in conditions(cfg):
                    test_shifted = apply_shift(test, shift, level, seed=seed)
                    cal_shifted = apply_shift(cal, shift, level, seed=seed)
                    align_imgs, calib_imgs, disjoint = split_calibration_pool(
                        cal_shifted, n_align, n_cal, seed=split_seed, allow_overlap=False
                    )

                    for method, (mode, kind) in methods.items():
                        aligner = make_aligner(mode, model, align_imgs if align_imgs else None)
                        scores = model.score(
                            test_shifted, align=aligner, batch_size=model_cfg["batch_size"]
                        )

                        if kind == "B3":
                            cal_scores = model.score(
                                calib_imgs, align=aligner, batch_size=model_cfg["batch_size"]
                            )
                            threshold = conformal_threshold(cal_scores, alpha)
                        else:
                            threshold = thr_src[mode]

                        metrics = image_metrics(scores, d["labels"], threshold)
                        rows.append(
                            {
                                "category": category,
                                "seed": seed,
                                "n": n,
                                "n_align": len(align_imgs),
                                "n_cal": len(calib_imgs),
                                "method": method,
                                "align_mode": mode or "none",
                                "threshold_kind": kind,
                                "shift_name": shift,
                                "level": level,
                                "auroc": metrics["auroc"],
                                "ap": metrics["ap"],
                                "f1": metrics["f1"],
                                "fpr": metrics["fpr"],
                                "fpr_gap": abs(metrics["fpr"] - alpha)
                                if np.isfinite(metrics["fpr"])
                                else np.nan,
                                "threshold": threshold,
                                "threshold_src": thr_src.get(mode, np.nan),
                                "guarantee": bool(has_guarantee(len(calib_imgs), alpha)),
                                "disjoint": bool(disjoint and disjoint_src),
                                "bank_size": model.bank_size,
                            }
                        )

                print(f"[{category} seed={seed}] n={n} termine")

    df = pd.DataFrame(rows)
    save_csv(df, cfg, args.out or "n_sweep.csv")

    shifted = df[df.shift_name != "none"]
    print("\n=== QR4 : performance moyenne vs n (conditions decalees) ===")
    table = (
        shifted.groupby(["n", "method"])[["auroc", "f1", "fpr", "fpr_gap"]]
        .agg(["mean", "std"])
        .round(3)
    )
    print(table.to_string())

    # Plus petit n dont la F1 moyenne est a moins d'un ecart-type de n=50.
    qr4 = {}
    for method in shifted.method.unique():
        sub = shifted[shifted.method == method]
        ref = sub[sub.n == sub.n.max()]
        if ref.empty:
            continue
        ref_mean = ref.f1.mean()
        ref_std = ref.f1.std(ddof=0)
        candidates = []
        for n in sorted(sub.n.unique()):
            value = sub[sub.n == n].f1.mean()
            if np.isfinite(value) and abs(value - ref_mean) <= max(ref_std, 0.01):
                candidates.append(int(n))
        qr4[method] = {
            "n_min_suffisant": min(candidates) if candidates else None,
            "f1_par_n": {
                int(n): float(sub[sub.n == n].f1.mean()) for n in sorted(sub.n.unique())
            },
        }

    print("\n=== QR4 : plus petit n suffisant (a 1 ecart-type de n=max) ===")
    for method, value in qr4.items():
        print(f"{method:12s} -> n = {value['n_min_suffisant']}")

    save_json(
        {
            "phase": "4_n_sweep",
            "metadata": run_metadata(cfg, "n_sweep.py"),
            "alpha": alpha,
            "n_values": args.n_values,
            "qr4": qr4,
            "n_rows": len(df),
        },
        cfg,
        "n_sweep.json",
    )


if __name__ == "__main__":
    main()
