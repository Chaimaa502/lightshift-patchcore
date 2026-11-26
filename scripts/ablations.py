"""Ablations : couches utilisees et taille du coreset.

Exemple :
    python scripts/ablations.py --ablation layers --categories bottle carpet \
        --coreset 0.01 --max-test 60 --shifts gamma --levels 2 4

    python scripts/ablations.py --ablation coreset --categories bottle carpet \
        --max-test 60 --shifts gamma --levels 2 4
"""

import argparse

import pandas as pd

from _common import add_common, build_config, conditions, print_setup, save_csv, set_seed

from lightshift.conformal import conformal_threshold
from lightshift.data import load_images, split_category
from lightshift.metrics import image_metrics
from lightshift.patchcore import PatchCore
from lightshift.shifts import apply_shift

LAYER_SETTINGS = [("layer2",), ("layer3",), ("layer2", "layer3")]
CORESET_SETTINGS = [0.01, 0.10, 0.25]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common(ap)
    ap.add_argument("--ablation", choices=["layers", "coreset"], required=True)
    ap.add_argument("--shifts", nargs="+", default=None)
    ap.add_argument("--levels", nargs="+", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    args = ap.parse_args()

    cfg = build_config(args)
    set_seed(cfg["seed"])
    print_setup(cfg)

    data_cfg, model_cfg = cfg["data"], cfg["model"]
    alpha = cfg["conformal"]["alpha"]
    settings = LAYER_SETTINGS if args.ablation == "layers" else CORESET_SETTINGS

    rows = []
    for category in data_cfg["categories"]:
        d = split_category(
            data_cfg["root"],
            category,
            holdout_frac=data_cfg["holdout_frac"],
            holdout_max=data_cfg["holdout_max"],
            seed=cfg["seed"],
            max_test=data_cfg["max_test"],
        )
        train = load_images(d["train"], data_cfg["image_size"], data_cfg["resize"])
        cal = load_images(d["cal"], data_cfg["image_size"], data_cfg["resize"])
        test = load_images(d["test"], data_cfg["image_size"], data_cfg["resize"])

        for setting in settings:
            layers = setting if args.ablation == "layers" else model_cfg["layers"]
            ratio = model_cfg["coreset_ratio"] if args.ablation == "layers" else setting

            model = PatchCore(
                device=cfg["_device"],
                pretrained=model_cfg["pretrained"],
                layers=layers,
                seed=cfg["seed"],
            ).fit(train, ratio=ratio, batch_size=model_cfg["batch_size"])

            threshold = conformal_threshold(
                model.score(cal, batch_size=model_cfg["batch_size"]), alpha
            )

            label = "+".join(layers) if args.ablation == "layers" else f"{ratio:.2f}"
            for shift, level in conditions(cfg):
                scores = model.score(
                    apply_shift(test, shift, level), batch_size=model_cfg["batch_size"]
                )
                metrics = image_metrics(scores, d["labels"], threshold)
                rows.append(
                    {
                        "ablation": args.ablation,
                        "setting": label,
                        "category": category,
                        "shift_name": shift,
                        "level": level,
                        "bank_size": len(model.bank),
                        **metrics,
                    }
                )
            print(f"[{category}] {args.ablation} = {label} termine")

    df = pd.DataFrame(rows)
    save_csv(df, cfg, args.out or f"ablation_{args.ablation}.csv")

    shifted = df[df.shift_name != "none"]
    print("\n=== Moyenne sur les conditions decalees ===")
    print(
        shifted.groupby("setting")[["auroc", "f1", "fpr", "bank_size"]]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
