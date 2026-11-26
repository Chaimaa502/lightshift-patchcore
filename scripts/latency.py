"""QR5 : cout en latence et en memoire de chaque brique.

Mesure :
  - temps de construction de la banque (fit) ;
  - taille de la banque (nombre de patchs, Mo) ;
  - latence de scoring par image (p50 / p95, batch = 1) ;
  - temps de calibration B2 + B3.

Exemple :
    python scripts/latency.py --categories bottle --coreset 0.10 --max-test 20
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from _common import (
    add_common,
    build_config,
    print_setup,
    run_metadata,
    save_csv,
    save_json,
    set_seed,
)

from lightshift.alignment import Aligner
from lightshift.conformal import conformal_threshold
from lightshift.data import load_images, split_calibration_pool, split_category
from lightshift.patchcore import PatchCore


def percentile(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    cfg = build_config(args)
    set_seed(cfg["seed"])
    print_setup(cfg)

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    alpha = cfg["conformal"]["alpha"]
    n_align = cfg["conformal"]["n_align"]
    n_cal = cfg["conformal"]["n_cal"]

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
        train = load_images(d["train"], data_cfg["image_size"], data_cfg["resize"])
        cal = load_images(d["cal"], data_cfg["image_size"], data_cfg["resize"])
        test = load_images(d["test"], data_cfg["image_size"], data_cfg["resize"])
        probe = test[: min(20, len(test))]

        base = PatchCore(
            device=cfg["_device"],
            pretrained=model_cfg["pretrained"],
            layers=model_cfg["layers"],
            seed=cfg["seed"],
            score_mode=model_cfg["score_mode"],
        )

        # --- construction -------------------------------------------------
        t0 = time.perf_counter()
        vanilla = base.clone(seed=cfg["seed"]).fit(
            train, ratio=model_cfg["coreset_ratio"], batch_size=model_cfg["batch_size"]
        )
        vanilla_fit = time.perf_counter() - t0

        from lightshift.shifts import augment

        t0 = time.perf_counter()
        b1 = base.clone(seed=cfg["seed"]).fit(
            torch.cat(
                [
                    train,
                    augment(
                        train,
                        copies=model_cfg["b1_copies"],
                        levels=model_cfg["b1_levels"],
                        names=cfg["shifts"]["names"],
                        seed=cfg["seed"],
                    ),
                ]
            ),
            bank_size=vanilla.bank_size,
            batch_size=model_cfg["batch_size"],
        )
        b1_fit = time.perf_counter() - t0

        align_imgs, calib_imgs, _ = split_calibration_pool(
            cal, n_align, n_cal, seed=cfg["seed"], allow_overlap=False
        )

        variants = {
            "vanilla": (vanilla, None, vanilla_fit),
            "B1": (b1, None, b1_fit),
            "B2a": (vanilla, "adabn", vanilla_fit),
            "B2b": (vanilla, "instance", vanilla_fit),
            "B2c": (vanilla, "coral", vanilla_fit),
            "B2a+B3": (vanilla, "adabn", vanilla_fit),
            "B2c+B3": (vanilla, "coral", vanilla_fit),
        }

        for name, (model, mode, fit_seconds) in variants.items():
            # --- calibration B2 (statistiques cibles) --------------------
            t0 = time.perf_counter()
            aligner = None
            if mode is not None:
                stats = (
                    model.channel_stats(align_imgs)
                    if mode in ("adabn", "coral")
                    else None
                )
                aligner = Aligner(mode, model.src, stats)
            if name.endswith("+B3"):
                scores = model.score(calib_imgs, align=aligner, batch_size=model_cfg["batch_size"])
                conformal_threshold(scores, alpha)
            calibration_seconds = time.perf_counter() - t0

            # --- latence de scoring (batch = 1) --------------------------
            # echauffement
            model.score(probe[:1], align=aligner, batch_size=1)
            latencies = []
            for _ in range(args.repeats):
                for i in range(len(probe)):
                    t0 = time.perf_counter()
                    model.score(probe[i : i + 1], align=aligner, batch_size=1)
                    latencies.append((time.perf_counter() - t0) * 1000)

            bank_mb = 0.0
            if model.bank is not None:
                bank_mb = model.bank.numel() * model.bank.element_size() / 1024**2

            rows.append(
                {
                    "category": category,
                    "method": name,
                    "align_mode": mode or "none",
                    "fit_seconds": fit_seconds,
                    "calibration_seconds": calibration_seconds,
                    "bank_size": model.bank_size,
                    "bank_mb": bank_mb,
                    "score_p50_ms": percentile(latencies, 50),
                    "score_p95_ms": percentile(latencies, 95),
                    "score_mean_ms": float(np.mean(latencies)) if latencies else np.nan,
                    "n_probe": len(probe),
                    "device": cfg["_device"],
                }
            )
            print(
                f"[{category}] {name:8s} fit {fit_seconds:6.1f}s  "
                f"banque {model.bank_size:6d} ({bank_mb:5.1f} Mo)  "
                f"p50 {rows[-1]['score_p50_ms']:7.1f} ms  "
                f"p95 {rows[-1]['score_p95_ms']:7.1f} ms"
            )

    df = pd.DataFrame(rows)
    save_csv(df, cfg, args.out or "latency.csv")

    print("\n=== QR5 : cout moyen ===")
    print(
        df.groupby("method")[
            ["fit_seconds", "calibration_seconds", "bank_mb", "score_p50_ms", "score_p95_ms"]
        ]
        .mean()
        .round(3)
        .to_string()
    )

    save_json(
        {
            "phase": "5_latency",
            "metadata": run_metadata(cfg, "latency.py"),
            "rows": df.to_dict(orient="records"),
        },
        cfg,
        "latency.json",
    )


if __name__ == "__main__":
    main()
