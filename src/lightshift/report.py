"""Tables et figures du rapport, a partir des CSV de `results/`.

Aucun calcul lourd ici : uniquement de l'agregation et du trace. Le notebook
07_report_figures peut aussi etre utilise ; ce module est la version scriptable
(utile en CI et sur Colab).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import bootstrap_ci  # noqa: E402

FIGSIZE = (7, 4)
DPI = 200


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _mean_ci(series, n_boot: int = 1000, seed: int = 0) -> dict:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "std": np.nan, "n": 0}
    lo, hi = bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return {
        "mean": float(np.mean(values)),
        "lo": lo,
        "hi": hi,
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "n": int(len(values)),
    }


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def table_phase1(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(4)


def table_phase2(df: pd.DataFrame) -> pd.DataFrame:
    shifted = df[df["shift_name"] != "none"]
    cols = [c for c in ["auroc", "f1_src", "f1_oracle", "fpr_src", "drift_layer2", "drift_layer3"] if c in shifted]
    table = shifted.groupby(["shift_name", "level"])[cols].mean().round(4).reset_index()
    base = df[df["shift_name"] == "none"][cols].mean().round(4)
    base_row = {"shift_name": "none", "level": 0, **base.to_dict()}
    return pd.concat([pd.DataFrame([base_row]), table], ignore_index=True)


def table_phase3(df: pd.DataFrame) -> pd.DataFrame:
    shifted = df[df["shift_name"] != "none"]
    rows = []
    for (method, kind), sub in shifted.groupby(["method", "threshold_kind"]):
        row = {"method": method, "threshold_kind": kind}
        for metric in ["auroc", "f1", "fpr", "fpr_gap"]:
            if metric in sub:
                row[metric] = _mean_ci(sub[metric])["mean"]
                row[f"{metric}_lo"] = _mean_ci(sub[metric])["lo"]
                row[f"{metric}_hi"] = _mean_ci(sub[metric])["hi"]
        row["n"] = len(sub)
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def table_n_sweep(df: pd.DataFrame) -> pd.DataFrame:
    shifted = df[df["shift_name"] != "none"]
    rows = []
    for (n, method), sub in shifted.groupby(["n", "method"]):
        row = {"n": n, "method": method}
        for metric in ["auroc", "f1", "fpr"]:
            stats = _mean_ci(sub[metric])
            row[metric] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
            row[f"{metric}_lo"] = stats["lo"]
            row[f"{metric}_hi"] = stats["hi"]
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def table_corruptions(df: pd.DataFrame) -> pd.DataFrame:
    shifted = df[df["corruption"] != "none"]
    cols = [c for c in ["auroc", "f1", "fpr", "fpr_gap", "pixel_auroc", "au_pro"] if c in shifted]
    return (
        shifted.groupby(["corruption", "method"])[cols]
        .mean()
        .round(4)
        .reset_index()
    )


def table_latency(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("method")[
            ["fit_seconds", "calibration_seconds", "bank_mb", "score_p50_ms", "score_p95_ms"]
        ]
        .mean()
        .round(3)
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_phase1(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["image_auroc"], width=0.4, label="obtenu")
    if "ref_auroc" in df:
        ax.bar(x + 0.2, df["ref_auroc"], width=0.4, label="article", alpha=0.7)
    ax.set_xticks(x, df["category"], rotation=30, ha="right")
    ax.set_ylim(0.8, 1.01)
    ax.set_ylabel("AUROC image")
    ax.set_title("Phase 1 - reproduction PatchCore vanilla")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, path)


def fig_phase2(df: pd.DataFrame, path: Path) -> None:
    shifted = df[df["shift_name"] != "none"]
    by_level = shifted.groupby("level")[["auroc", "f1_src", "f1_oracle"]].mean()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(by_level.index, by_level["auroc"], marker="o", label="AUROC")
    ax.plot(by_level.index, by_level["f1_src"], marker="s", label="F1 @ seuil source")
    ax.plot(by_level.index, by_level["f1_oracle"], marker="^", ls="--", label="F1 oracle")
    base = df[df["shift_name"] == "none"]
    if not base.empty:
        ax.axhline(base["auroc"].mean(), color="C0", ls=":", alpha=0.5)
    ax.set_xlabel("severite du decalage")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Phase 2 - degradation sous decalage photometrique")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def fig_phase2_fpr(df: pd.DataFrame, path: Path, alpha: float = 0.05) -> None:
    shifted = df[df["shift_name"] != "none"]
    by_level = shifted.groupby("level")[["fpr_src"]].mean()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(by_level.index, by_level["fpr_src"], marker="o", color="C3", label="FPR @ seuil source")
    ax.axhline(alpha, color="k", ls="--", label=f"alpha = {alpha}")
    ax.set_xlabel("severite du decalage")
    ax.set_ylabel("FPR")
    ax.set_ylim(0, 1.05)
    ax.set_title("Phase 2 - la calibration se degrade avant le ranking")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def fig_drift(df: pd.DataFrame, path: Path) -> None:
    shifted = df[df["shift_name"] != "none"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for layer in ["layer2", "layer3"]:
        column = f"drift_{layer}"
        if column in shifted:
            ax.scatter(shifted[column], shifted["auroc"], s=16, alpha=0.7, label=layer)
    ax.set_xlabel("derive des statistiques de canal")
    ax.set_ylabel("AUROC image")
    ax.set_title("QR1 - derive vs performance")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def fig_methods(df: pd.DataFrame, path: Path) -> None:
    shifted = df[df["shift_name"] != "none"]
    b3 = shifted[shifted["threshold_kind"] == "B3"]
    data = b3 if not b3.empty else shifted
    table = data.groupby("method")[["auroc", "f1", "fpr"]].mean().sort_values("f1", ascending=False)
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(table)), 4.2))
    ax.bar(x - 0.2, table["auroc"], width=0.4, label="AUROC")
    ax.bar(x + 0.2, table["f1"], width=0.4, label="F1")
    ax.set_xticks(x, table.index, rotation=40, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("score moyen (conditions decalees)")
    ax.set_title("Phase 3 - comparaison des methodes")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, path)


def fig_calibration(df: pd.DataFrame, path: Path, alpha: float = 0.05) -> None:
    shifted = df[df["shift_name"] != "none"]
    b3 = shifted[shifted["threshold_kind"] == "B3"]
    data = b3 if not b3.empty else shifted
    table = data.groupby("method")[["fpr"]].mean().sort_values("fpr")
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(table)), 4.2))
    ax.bar(range(len(table)), table["fpr"], color="#E45756")
    ax.axhline(alpha, color="k", ls="--", label=f"alpha = {alpha}")
    ax.set_xticks(range(len(table)), table.index, rotation=40, ha="right")
    ax.set_ylabel("FPR moyen")
    ax.set_title("Phase 3 - calibration : FPR reel vs FPR vise")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, path)


def fig_methods_by_shift(df: pd.DataFrame, path: Path) -> None:
    shifted = df[df["shift_name"] != "none"]
    b3 = shifted[shifted["threshold_kind"] == "B3"]
    data = b3 if not b3.empty else shifted
    pivot = data.pivot_table(index="method", columns="shift_name", values="f1")
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(pivot.columns)), 0.55 * len(pivot) + 2))
    image = ax.imshow(pivot.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title("F1 par type de decalage")
    fig.colorbar(image, ax=ax, label="F1")
    _save(fig, path)


def fig_n_sweep(df: pd.DataFrame, path: Path) -> None:
    shifted = df[df["shift_name"] != "none"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for method in shifted["method"].unique():
        sub = shifted[shifted["method"] == method]
        stats = sub.groupby("n")["f1"].agg(["mean", "std"]).sort_index()
        ax.plot(stats.index, stats["mean"], marker="o", label=method)
        ax.fill_between(
            stats.index,
            stats["mean"] - stats["std"].fillna(0),
            stats["mean"] + stats["std"].fillna(0),
            alpha=0.12,
        )
    ax.set_xlabel("n images normales cibles")
    ax.set_ylabel("F1 moyen")
    ax.set_title("QR4 - combien d'images cibles ?")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def fig_corruptions(df: pd.DataFrame, path: Path) -> None:
    shifted = df[df["corruption"] != "none"]
    pivot = shifted.pivot_table(index="method", columns="corruption", values="f1")
    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(pivot.columns)), 0.6 * len(pivot) + 2))
    image = ax.imshow(pivot.values, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title("QR6 - limites sur corruptions non photometriques (F1)")
    fig.colorbar(image, ax=ax, label="F1")
    _save(fig, path)


def fig_latency(df: pd.DataFrame, path: Path) -> None:
    table = df.groupby("method")[["score_p50_ms", "score_p95_ms"]].mean()
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(table)), 4))
    ax.bar(x - 0.2, table["score_p50_ms"], width=0.4, label="p50")
    ax.bar(x + 0.2, table["score_p95_ms"], width=0.4, label="p95")
    ax.set_xticks(x, table.index, rotation=40, ha="right")
    ax.set_ylabel("latence par image (ms)")
    ax.set_title("QR5 - cout de scoring")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, path)


def fig_coverage(df: pd.DataFrame, path: Path) -> None:
    sim = df[df["source"] == "simulation"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for alpha, sub in sim.groupby("alpha"):
        sub = sub.sort_values("n")
        ax.plot(sub["n"], sub["fpr_mean"], marker="o", label=f"alpha={alpha}")
        ax.axhline(alpha, color="k", ls=":", alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlabel("n images de calibration")
    ax.set_ylabel("FPR moyen (simulation)")
    ax.set_title("B3 - garantie de couverture en pratique")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def export_all(results_dir: str | Path, alpha: float = 0.05) -> dict:
    results_dir = Path(results_dir)
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "phase1": _read(results_dir / "phase1_vanilla.csv"),
        "phase2": _read(results_dir / "phase2_pilot.csv"),
        "phase3": _read(results_dir / "phase3_methods.csv"),
        "n_sweep": _read(results_dir / "n_sweep.csv"),
        "corruptions": _read(results_dir / "corruptions.csv"),
        "latency": _read(results_dir / "latency.csv"),
        "coverage": _read(results_dir / "conformal_coverage.csv"),
    }

    exported = []
    if data["phase1"] is not None:
        table_phase1(data["phase1"]).to_csv(tables_dir / "table_phase1.csv", index=False)
        fig_phase1(data["phase1"], figures_dir / "fig1_reproduction.png")
        exported += ["table_phase1.csv", "fig1_reproduction.png"]

    if data["phase2"] is not None:
        table_phase2(data["phase2"]).to_csv(tables_dir / "table_phase2.csv", index=False)
        fig_phase2(data["phase2"], figures_dir / "fig2_degradation.png")
        fig_phase2_fpr(data["phase2"], figures_dir / "fig3_fpr_source.png", alpha)
        fig_drift(data["phase2"], figures_dir / "fig4_drift_vs_auroc.png")
        exported += ["table_phase2.csv", "fig2_degradation.png", "fig3_fpr_source.png", "fig4_drift_vs_auroc.png"]

    if data["phase3"] is not None:
        table_phase3(data["phase3"]).to_csv(tables_dir / "table_phase3.csv", index=False)
        fig_methods(data["phase3"], figures_dir / "fig5_methods.png")
        fig_calibration(data["phase3"], figures_dir / "fig6_calibration.png", alpha)
        fig_methods_by_shift(data["phase3"], figures_dir / "fig7_f1_by_shift.png")
        exported += ["table_phase3.csv", "fig5_methods.png", "fig6_calibration.png", "fig7_f1_by_shift.png"]

    if data["n_sweep"] is not None:
        table_n_sweep(data["n_sweep"]).to_csv(tables_dir / "table_n_sweep.csv", index=False)
        fig_n_sweep(data["n_sweep"], figures_dir / "fig8_n_sweep.png")
        exported += ["table_n_sweep.csv", "fig8_n_sweep.png"]

    if data["corruptions"] is not None:
        table_corruptions(data["corruptions"]).to_csv(tables_dir / "table_corruptions.csv", index=False)
        fig_corruptions(data["corruptions"], figures_dir / "fig9_corruptions.png")
        exported += ["table_corruptions.csv", "fig9_corruptions.png"]

    if data["latency"] is not None:
        table_latency(data["latency"]).to_csv(tables_dir / "table_latency.csv", index=False)
        fig_latency(data["latency"], figures_dir / "fig10_latency.png")
        exported += ["table_latency.csv", "fig10_latency.png"]

    if data["coverage"] is not None:
        fig_coverage(data["coverage"], figures_dir / "fig11_conformal_coverage.png")
        exported += ["fig11_conformal_coverage.png"]

    summary = _summary_markdown(data, alpha)
    (results_dir / "REPORT_SUMMARY.md").write_text(summary, encoding="utf-8")
    exported.append("REPORT_SUMMARY.md")
    return {"results_dir": str(results_dir), "exported": exported}


def _summary_markdown(data: dict, alpha: float) -> str:
    lines = ["# LightShift-PatchCore - resume automatique", ""]
    lines.append(f"Genere depuis `{Path('results')}`. alpha = {alpha}.")
    lines.append("")

    if data["phase1"] is not None:
        df = data["phase1"]
        lines.append("## Phase 1 - reproduction")
        lines.append("")
        for _, row in df.iterrows():
            go = row.get("GO", "")
            lines.append(
                f"- **{row['category']}** : AUROC {row['image_auroc']:.4f}, "
                f"pixel {row.get('pixel_auroc', float('nan')):.4f}, "
                f"AU-PRO {row.get('au_pro', float('nan')):.4f} "
                f"(GO={go})"
            )
        lines.append("")

    if data["phase2"] is not None:
        df = data["phase2"]
        base = df[df["shift_name"] == "none"]
        shifted = df[df["shift_name"] != "none"]
        lines.append("## Phase 2 - degradation (QR1/QR2)")
        lines.append("")
        lines.append("| Metrique | Reference | Decale | Chute |")
        lines.append("|---|---|---|---|")
        for col in ["auroc", "f1_src", "f1_oracle"]:
            b, s = base[col].mean(), shifted[col].mean()
            lines.append(f"| {col} | {b:.3f} | {s:.3f} | {b - s:+.3f} |")
        lines.append(
            f"| FPR @ seuil source | {base['fpr_src'].mean():.3f} | "
            f"{shifted['fpr_src'].mean():.3f} | alpha={alpha} |"
        )
        lines.append("")

    if data["phase3"] is not None:
        df = data["phase3"]
        shifted = df[df["shift_name"] != "none"]
        table = shifted.groupby("method")[["auroc", "f1", "fpr"]].mean().sort_values("f1", ascending=False)
        lines.append("## Phase 3 - methodes")
        lines.append("")
        lines.append("| Methode | AUROC | F1 | FPR |")
        lines.append("|---|---|---|---|")
        for method, row in table.iterrows():
            lines.append(f"| {method} | {row['auroc']:.3f} | {row['f1']:.3f} | {row['fpr']:.3f} |")
        lines.append("")

    if data["n_sweep"] is not None:
        df = data["n_sweep"]
        shifted = df[df["shift_name"] != "none"]
        lines.append("## QR4 - nombre d'images cibles")
        lines.append("")
        table = shifted.groupby(["n", "method"])["f1"].mean().unstack()
        lines.append(table.round(3).to_string())
        lines.append("")

    if data["corruptions"] is not None:
        df = data["corruptions"]
        shifted = df[df["corruption"] != "none"]
        lines.append("## QR6 - corruptions non photometriques")
        lines.append("")
        table = shifted.groupby("method")[["auroc", "f1"]].mean()
        lines.append(table.round(3).to_string())
        lines.append("")

    if data["latency"] is not None:
        df = data["latency"]
        lines.append("## QR5 - latence")
        lines.append("")
        table = df.groupby("method")[["score_p50_ms", "score_p95_ms", "bank_mb"]].mean()
        lines.append(table.round(2).to_string())
        lines.append("")

    lines.append("## Fichiers")
    lines.append("")
    lines.append("- `tables/` : tableaux CSV")
    lines.append("- `figures/` : figures PNG 200 dpi")
    lines.append("- JSON detailles : `phase1_vanilla.json`, `phase2_pilot.json`, `phase3_summary.json`, etc.")
    lines.append("")
    return "\n".join(lines)

