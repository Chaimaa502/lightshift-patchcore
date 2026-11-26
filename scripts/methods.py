"""Phase 3 : comparer vanilla, B1, B2 (a/b/c) et B3 (seuil conforme).

Chaque variante est evaluee avec deux seuils :
    <variante>      -> seuil source (choisi sous l'eclairage de reference)
    <variante>+B3   -> seuil conforme recalibre sur n images normales cibles

Exemple :
    python scripts/methods.py --categories bottle carpet hazelnut \
        --coreset 0.10 --shifts gamma contrast --levels 2 4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _common import (
    add_common,
    build_config,
    conditions,
    log_mlflow,
    print_setup,
    run_metadata,
    save_csv,
    save_json,
    seed_list,
    set_seed,
)

from lightshift.alignment import Aligner
from lightshift.conformal import conformal_threshold, has_guarantee, n_min
from lightshift.data import (
    load_images,
    split_calibration_pool,
    split_category,
)
from lightshift.metrics import (
    bootstrap_ci_paired,
    bootstrap_image_metric,
    image_metrics,
    paired_wilcoxon,
)
from lightshift.patchcore import PatchCore, drift
from lightshift.shifts import apply_shift, shift_family

# nom -> (clef du modele, mode d'alignement B2)
VARIANTS = {
    "vanilla": ("vanilla", None),
    "B1": ("B1", None),
    "B2a": ("vanilla", "adabn"),
    "B2b": ("vanilla", "instance"),
    "B2c": ("vanilla", "coral"),
    "B1+B2a": ("B1", "adabn"),
    "B1+B2c": ("B1", "coral"),
}


def make_aligner(mode: str | None, model: PatchCore, target_images):
    if mode in (None, "identity"):
        return None
    stats = model.channel_stats(target_images) if mode in ("adabn", "coral") else None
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
    allow_overlap = cfg["conformal"].get("allow_overlap", False)
    n_boot = cfg["evaluation"].get("bootstrap", 1000)
    seeds = seed_list(cfg)
    split_seed = cfg["seed"]

    print(
        f"B2 : n_align = {n_align} images | B3 : n_cal = {n_cal} images | "
        f"alpha = {alpha} | graines = {seeds}"
    )
    if n_cal < n_min(alpha):
        print(f"ATTENTION : n_cal < {n_min(alpha)} -> pas de garantie conforme pour alpha={alpha}")

    # Un seul reseau gele, partage par tous les modeles (gain de temps memoire).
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
        if not d["cal"]:
            raise RuntimeError("Pas d'images de calibration : augmenter le holdout.")

        train = load_images(d["train"], data_cfg["image_size"], data_cfg["resize"])
        cal = load_images(d["cal"], data_cfg["image_size"], data_cfg["resize"])
        test = load_images(d["test"], data_cfg["image_size"], data_cfg["resize"])

        for seed in seeds:
            set_seed(seed)
            vanilla = base.clone(seed=seed).fit(
                train,
                ratio=model_cfg["coreset_ratio"],
                batch_size=model_cfg["batch_size"],
            )
            # B1 : memes images + augmentations photometriques, MEME taille de banque.
            augmented = torch_cat_augment(train, model_cfg, cfg, seed)
            b1 = base.clone(seed=seed).fit(
                augmented,
                bank_size=vanilla.bank_size,
                batch_size=model_cfg["batch_size"],
            )
            models = {"vanilla": vanilla, "B1": b1}
            print(
                f"[{category} seed={seed}] banque : vanilla {vanilla.bank_size} | "
                f"B1 {b1.bank_size} (budget egal)"
            )

            # Seuils source, par variante, sur des images de reference DISJOINTES
            # de celles utilisees pour l'alignement.
            align_src, calib_src, src_disjoint = split_calibration_pool(
                cal, n_align, n_cal, seed=split_seed, allow_overlap=allow_overlap
            )
            thr_src = {}
            for name, (model_key, mode) in VARIANTS.items():
                model = models[model_key]
                aligner = make_aligner(mode, model, align_src if align_src else None)
                scores = model.score(calib_src, align=aligner, batch_size=model_cfg["batch_size"])
                thr_src[name] = conformal_threshold(scores, alpha)

            for shift, level in conditions(cfg):
                test_shifted = apply_shift(test, shift, level, seed=seed)
                cal_shifted = apply_shift(cal, shift, level, seed=seed)
                align_imgs, calib_imgs, disjoint = split_calibration_pool(
                    cal_shifted,
                    n_align,
                    n_cal,
                    seed=split_seed,
                    allow_overlap=allow_overlap,
                )
                channel_drift = drift(models["vanilla"].src, models["vanilla"].channel_stats(cal_shifted))

                for name, (model_key, mode) in VARIANTS.items():
                    model = models[model_key]
                    aligner = make_aligner(mode, model, align_imgs if align_imgs else None)

                    t0 = time.perf_counter()
                    scores = model.score(
                        test_shifted, align=aligner, batch_size=model_cfg["batch_size"]
                    )
                    score_seconds = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    cal_scores = model.score(
                        calib_imgs, align=aligner, batch_size=model_cfg["batch_size"]
                    )
                    calibration_seconds = time.perf_counter() - t0
                    thr_b3 = conformal_threshold(cal_scores, alpha)

                    for suffix, threshold in (("", thr_src[name]), ("+B3", thr_b3)):
                        metrics = image_metrics(scores, d["labels"], threshold)
                        row = {
                            "category": category,
                            "seed": seed,
                            "shift_name": shift,
                            "family": shift_family(shift),
                            "level": level,
                            "method": name + suffix,
                            "variant": name,
                            "threshold_kind": "B3" if suffix else "source",
                            "align_mode": mode or "none",
                            "auroc": metrics["auroc"],
                            "ap": metrics["ap"],
                            "f1": metrics["f1"],
                            "fpr": metrics["fpr"],
                            "precision": metrics["precision"],
                            "recall": metrics["recall"],
                            "fpr_gap": abs(metrics["fpr"] - alpha)
                            if np.isfinite(metrics["fpr"])
                            else np.nan,
                            "threshold": threshold,
                            "threshold_src": thr_src[name],
                            "n_align": len(align_imgs),
                            "n_cal": len(calib_imgs),
                            "disjoint": bool(disjoint and src_disjoint),
                            "bank_size": model.bank_size,
                            "n_test": len(d["test"]),
                            "n_normal": int((d["labels"] == 0).sum()),
                            "n_defect": int((d["labels"] == 1).sum()),
                            "score_ms_per_image": 1000 * score_seconds / max(len(test), 1),
                            "calibration_ms": 1000 * calibration_seconds,
                            "score_mode": model_cfg["score_mode"],
                        }
                        for layer, value in channel_drift.items():
                            row[f"drift_{layer}"] = value
                        for metric_name in ("auroc", "f1", "fpr"):
                            lo, hi = bootstrap_image_metric(
                                scores,
                                d["labels"],
                                threshold,
                                metric=metric_name,
                                n_boot=n_boot,
                                seed=seed,
                            )
                            row[f"{metric_name}_lo"] = lo
                            row[f"{metric_name}_hi"] = hi
                        rows.append(row)

                print(
                    f"[{category} seed={seed}] {shift} niv {level} termine "
                    f"(F1 B2a+B3 = {rows[-1]['f1']:.3f})"
                )

    df = pd.DataFrame(rows)
    save_csv(df, cfg, args.out or "phase3_methods.csv")

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    shifted = df[df.shift_name != "none"].copy()
    reference = df[df.shift_name == "none"].copy()

    print(f"\n=== Moyenne sur toutes les conditions decalees (alpha vise = {alpha}) ===")
    table = (
        shifted.groupby(["method", "threshold_kind"])[["auroc", "f1", "fpr", "fpr_gap", "score_ms_per_image"]]
        .mean()
        .round(3)
        .sort_values("f1", ascending=False)
    )
    print(table.to_string())

    print("\n=== F1 par type de decalage (meilleur seuil de chaque methode) ===")
    best = shifted.sort_values("f1").groupby(["method", "category", "seed", "shift_name", "level"]).tail(1)
    print(best.pivot_table(index="method", columns="shift_name", values="f1").round(3).to_string())

    print(
        "\nLecture : B2 doit surtout relever l'AUROC ; B3 doit ramener le FPR vers alpha "
        "(fpr_gap petit)."
    )

    # ------------------------------------------------------------------
    # QR3 : comparaisons appariees
    # ------------------------------------------------------------------
    def paired(method_a: str, method_b: str, metric: str) -> dict:
        keys = ["category", "seed", "shift_name", "level"]
        a = shifted[shifted.method == method_a][keys + [metric]].rename(columns={metric: "a"})
        b = shifted[shifted.method == method_b][keys + [metric]].rename(columns={metric: "b"})
        merged = a.merge(b, on=keys, how="inner").dropna()
        if merged.empty:
            return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_value": float("nan"), "n": 0}
        diff, lo, hi = bootstrap_ci_paired(
            merged["a"], merged["b"], n_boot=n_boot, seed=cfg["seed"]
        )
        test = paired_wilcoxon(merged["a"], merged["b"])
        return {
            "diff": diff,
            "lo": lo,
            "hi": hi,
            "p_value": test["p_value"],
            "n": int(len(merged)),
        }

    comparisons = {
        "B3_seul_vs_vanilla": {
            m: paired("vanilla+B3", "vanilla", m) for m in ("auroc", "f1", "fpr")
        },
        "B2a_seul_vs_vanilla": {
            m: paired("B2a", "vanilla", m) for m in ("auroc", "f1", "fpr")
        },
        "B2a_plus_B3_vs_vanilla": {
            m: paired("B2a+B3", "vanilla", m) for m in ("auroc", "f1", "fpr")
        },
        "B2a_plus_B3_vs_vanilla_plus_B3": {
            m: paired("B2a+B3", "vanilla+B3", m) for m in ("auroc", "f1", "fpr")
        },
        "B1_vs_vanilla": {m: paired("B1", "vanilla", m) for m in ("auroc", "f1", "fpr")},
        "B1_plus_B2a_plus_B3_vs_B2a_plus_B3": {
            m: paired("B1+B2a+B3", "B2a+B3", m) for m in ("auroc", "f1", "fpr")
        },
    }

    print("\n=== QR3 : comparaisons appariees (IC bootstrap 95%) ===")
    for name, values in comparisons.items():
        print(f"{name}")
        for metric, result in values.items():
            print(
                f"  {metric:5s} : {result['diff']:+.3f} "
                f"[{result['lo']:+.3f}, {result['hi']:+.3f}] p={result['p_value']:.3g} "
                f"(n={result['n']})"
            )

    summary = {
        "phase": "3_methods",
        "metadata": run_metadata(cfg, "methods.py"),
        "alpha": alpha,
        "n_align": n_align,
        "n_cal": n_cal,
        "seeds": seeds,
        "table": table.reset_index().to_dict(orient="records"),
        "qr3_paired": comparisons,
        "f1_by_shift": best.pivot_table(
            index="method", columns="shift_name", values="f1"
        ).round(4).to_dict(),
        "n_rows": len(df),
    }
    save_json(summary, cfg, "phase3_summary.json")
    log_mlflow(
        cfg,
        run_name="phase3_methods",
        params={"alpha": alpha, "n_align": n_align, "n_cal": n_cal, "seeds": seeds},
        metrics={},
        artifacts=[Path(cfg["_root"]) / cfg["results_dir"] / (args.out or "phase3_methods.csv")],
    )


def torch_cat_augment(train, model_cfg, cfg, seed):
    """B1 : images originales + copies photometriques (meme graine)."""
    import torch

    from lightshift.shifts import augment

    return torch.cat(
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
    )


if __name__ == "__main__":
    main()
