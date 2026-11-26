"""Metriques image, pixel et calibration.

Rappel : l'AUROC mesure le RANKING (independant du seuil), le F1 / FPR mesure
la CALIBRATION (depend du seuil). Ne pas confondre les deux dans le rapport.

Contenu :
  - image : AUROC, AP, F1, FPR, precision/recall, seuil oracle ;
  - pixel : AUROC pixel (global et moyenne par image), AU-PRO (limite FPR) ;
  - statistiques : bootstrap percentile, bootstrap apparie, Wilcoxon, Spearman.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
def ranking_metrics(scores, labels) -> dict:
    """Metriques independantes du seuil."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "ap": float("nan")}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def image_metrics(scores, labels, threshold: float) -> dict:
    """AUROC / AP / F1 / FPR a un seuil fixe. labels : 1 = defaut, 0 = normal."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    pred = scores > threshold
    out = ranking_metrics(scores, labels)

    tp = int(np.sum(pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1)))
    tn = int(np.sum(~pred & (labels == 0)))

    out.update(
        {
            "f1": float(f1_score(labels, pred, zero_division=0)),
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
            "tpr": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
            "accuracy": float((tp + tn) / len(labels)) if len(labels) else float("nan"),
            "balanced_accuracy": float(
                0.5 * (tp / (tp + fn) if (tp + fn) else 0.0)
                + 0.5 * (tn / (tn + fp) if (tn + fp) else 0.0)
            ),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "threshold": float(threshold),
        }
    )
    return out


def oracle_f1(scores, labels) -> float:
    """Meilleur F1 possible avec le meilleur seuil (borne haute, triche sur le test)."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if len(np.unique(labels)) < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(np.max(f1))


def threshold_at_fpr(normal_scores, alpha: float) -> float:
    """Seuil empirique qui laisse environ alpha des normaux au-dessus.

    Sert de comparaison "oracle FPR" (choisi sur les normaux de test) ; ce n'est
    PAS le seuil conforme (qui ne regarde jamais le test).
    """
    scores = np.sort(np.asarray(normal_scores, dtype=float).reshape(-1))
    n = len(scores)
    if n == 0:
        return float("nan")
    k = int(np.ceil((1 - alpha) * n))
    return float(scores[min(max(k, 1), n) - 1])


# ---------------------------------------------------------------------------
# Pixel
# ---------------------------------------------------------------------------
def pixel_auroc(maps, masks, per_image: bool = False) -> float:
    """AUROC pixel. maps : (N, H, W), masks : (N, H, W) booleens.

    per_image=True : moyenne des AUROC par image defectueuse (comme certaines
    implementations MVTec) ; sinon AUROC global sur tous les pixels.
    """
    maps = np.asarray(maps, dtype=float)
    masks = np.asarray(masks, dtype=bool)

    if not per_image:
        flat_maps = maps.reshape(-1)
        flat_masks = masks.reshape(-1)
        if flat_masks.all() or not flat_masks.any():
            return float("nan")
        return float(roc_auc_score(flat_masks, flat_maps))

    values = []
    for amap, mask in zip(maps, masks):
        if mask.all() or not mask.any():
            continue
        values.append(roc_auc_score(mask.reshape(-1), amap.reshape(-1)))
    return float(np.mean(values)) if values else float("nan")


def pixel_ap(maps, masks) -> float:
    maps = np.asarray(maps, dtype=float).reshape(-1)
    masks = np.asarray(masks, dtype=bool).reshape(-1)
    if masks.all() or not masks.any():
        return float("nan")
    return float(average_precision_score(masks, maps))


def pro_curve(anomaly_maps, ground_truth_maps):
    """Courbe PRO (Per-Region Overlap), algorithme de MVTec AD.

    Pour chaque composante connexe de defaut, la PRO mesure la fraction de la
    region couverte par les predictions, moyennee sur les regions. La courbe est
    tracee en fonction du FPR global.
    """
    from scipy.ndimage import label

    maps = [np.asarray(m, dtype=float) for m in anomaly_maps]
    gts = [np.asarray(g).astype(bool) for g in ground_truth_maps]
    if not maps:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    structure = np.ones((3, 3), dtype=int)
    num_ok_pixels = 0
    num_regions = 0
    scores, fp_changes, pro_changes = [], [], []

    for amap, gt in zip(maps, gts):
        labeled, n_components = label(gt, structure)
        num_regions += int(n_components)
        ok = labeled == 0
        num_ok_pixels += int(ok.sum())

        fp = ok.astype(np.float64)
        pro = np.zeros_like(amap, dtype=np.float64)
        for k in range(1, n_components + 1):
            region = labeled == k
            size = int(region.sum())
            if size:
                pro[region] = 1.0 / size

        scores.append(amap.reshape(-1))
        fp_changes.append(fp.reshape(-1))
        pro_changes.append(pro.reshape(-1))

    if num_regions == 0 or num_ok_pixels == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    scores = np.concatenate(scores)
    fp = np.concatenate(fp_changes)
    pro = np.concatenate(pro_changes)

    order = np.argsort(scores, kind="mergesort")[::-1]
    scores = scores[order]
    fprs = np.cumsum(fp[order]) / num_ok_pixels
    pros = np.cumsum(pro[order]) / num_regions

    keep = np.append(np.diff(scores) != 0, True)
    fprs = np.clip(fprs[keep], None, 1.0)
    pros = np.clip(pros[keep], None, 1.0)

    return (
        np.concatenate(([0.0], fprs, [1.0])),
        np.concatenate(([0.0], pros, [1.0])),
    )


def au_pro(anomaly_maps, ground_truth_maps, fpr_limit: float = 0.3, n_grid: int = 200) -> float:
    """Aire sous la courbe PRO jusqu'a `fpr_limit`, normalisee par la limite."""
    fprs, pros = pro_curve(anomaly_maps, ground_truth_maps)
    if not 0 < fpr_limit <= 1:
        raise ValueError("fpr_limit doit etre dans (0, 1]")
    if fprs[-1] <= 0:
        return float("nan")
    limit = min(fpr_limit, float(fprs[-1]))
    grid = np.linspace(0.0, limit, n_grid)
    values = np.interp(grid, fprs, pros)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(values, grid) / limit)


# ---------------------------------------------------------------------------
# Statistiques
# ---------------------------------------------------------------------------
def bootstrap_ci(
    values,
    statistic=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Intervalle de confiance par bootstrap (percentile)."""
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])

    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        stats[i] = statistic(sample)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def bootstrap_ci_paired(
    a,
    b,
    statistic=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """IC bootstrap de la difference statistique(a) - statistique(b), apparie.

    Retourne (difference, borne_basse, borne_haute). Si l'IC exclut 0, la
    difference est significative au niveau alpha (approximation percentile).
    """
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    if len(a) != len(b):
        raise ValueError("a et b doivent avoir la meme longueur")
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")

    diff = float(statistic(a) - statistic(b))
    if len(a) == 1:
        return diff, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), size=len(a))
        stats[i] = statistic(a[idx]) - statistic(b[idx])
    return diff, float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_wilcoxon(a, b) -> dict:
    """Test de Wilcoxon apparie (non parametrique)."""
    from scipy.stats import wilcoxon

    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 5 or np.allclose(a, b):
        return {"statistic": float("nan"), "p_value": float("nan"), "n": int(len(a))}
    result = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(len(a)),
    }


def spearman_with_ci(x, y, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Correlation de Spearman + IC bootstrap."""
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return {"rho": float("nan"), "p_value": float("nan"), "lo": float("nan"), "hi": float("nan")}

    rho, p_value = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), size=len(x))
        if len(np.unique(x[idx])) < 2 or len(np.unique(y[idx])) < 2:
            continue
        boot.append(spearmanr(x[idx], y[idx]).statistic)
    lo, hi = (
        (float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2)))
        if boot
        else (float("nan"), float("nan"))
    )
    return {"rho": float(rho), "p_value": float(p_value), "lo": lo, "hi": hi}


def calibration_gap(fpr: float, alpha: float) -> float:
    """|FPR reel - alpha| : plus petit = mieux calibre."""
    return float(abs(fpr - alpha)) if np.isfinite(fpr) else float("nan")


def mean_ci(values, n_boot: int = 2000, seed: int = 0) -> dict:
    values = np.asarray(values, dtype=float).reshape(-1)
    lo, hi = bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return {
        "mean": float(np.nanmean(values)) if len(values) else float("nan"),
        "lo": lo,
        "hi": hi,
        "n": int(np.isfinite(values).sum()),
    }


def bootstrap_image_metric(
    scores,
    labels,
    threshold: float,
    metric: str = "auroc",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """IC bootstrap d'une metrique image (AUROC, AP, F1, FPR).

    Re-echantillonne les images (scores + labels ensemble), pas les pixels.
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(scores), size=len(scores))
        s, y = scores[idx], labels[idx]
        if metric in ("auroc", "ap") and len(np.unique(y)) < 2:
            continue
        if metric == "auroc":
            values.append(roc_auc_score(y, s))
        elif metric == "ap":
            values.append(average_precision_score(y, s))
        elif metric == "f1":
            values.append(f1_score(y, s > threshold, zero_division=0))
        elif metric == "fpr":
            negatives = y == 0
            values.append(float((s[negatives] > threshold).mean()) if negatives.any() else np.nan)
        else:
            raise ValueError(f"Metrique inconnue : {metric}")
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))

