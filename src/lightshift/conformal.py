"""Brique B3 : seuil conforme (split conformal).

Theorie : si les scores de calibration et de test sont echangeables, alors
P(score_test > seuil) <= alpha. Le seuil est le ceil((n+1)(1-alpha))-ieme
score dans l'ordre CROISSANT (pas decroissant).

Attention : la garantie est marginale (en moyenne sur les images), pas
conditionnelle a chaque image. Elle suppose aussi l'echangeabilite : un
eclairage qui continue de deriver apres la calibration la viole.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_threshold(cal_scores, alpha: float) -> float:
    """Seuil conforme a partir de n scores normaux de calibration."""
    if not 0 < alpha < 1:
        raise ValueError("alpha doit etre dans (0, 1)")

    scores = np.sort(np.asarray(cal_scores, dtype=float).reshape(-1))
    n = len(scores)
    if n == 0:
        raise ValueError("cal_scores est vide")

    k = math.ceil((n + 1) * (1 - alpha))
    # Si k > n, la garantie n'existe pas : on renvoie le max (conservateur),
    # et `calibrate` signale guarantee=False.
    return float(scores[min(k, n) - 1])


def calibrate(cal_scores, alpha: float) -> dict:
    """Seuil + metadonnees utiles pour le rapport."""
    scores = np.asarray(cal_scores, dtype=float).reshape(-1)
    n = len(scores)
    threshold = conformal_threshold(scores, alpha)
    k = math.ceil((n + 1) * (1 - alpha))
    return {
        "threshold": threshold,
        "alpha": float(alpha),
        "n": int(n),
        "k": int(k),
        "guarantee": bool(n >= n_min(alpha)),
        "n_min": int(n_min(alpha)),
    }


def n_min(alpha: float) -> int:
    """Plus petit n pour lequel la garantie existe : n >= 1/alpha - 1."""
    if not 0 < alpha < 1:
        raise ValueError("alpha doit etre dans (0, 1)")
    return math.ceil(1 / alpha - 1)


def has_guarantee(n: int, alpha: float) -> bool:
    """La garantie de couverture est-elle valide avec n images ?"""
    return n >= n_min(alpha)


def conformal_pvalue(cal_scores, score: float) -> float:
    """p-value conforme : (1 + #{cal >= score}) / (n + 1).

    Petite p-value = score de test inhabituellement grand = anomalie.
    """
    scores = np.asarray(cal_scores, dtype=float).reshape(-1)
    n = len(scores)
    if n == 0:
        raise ValueError("cal_scores est vide")
    return float((1 + np.sum(scores >= score)) / (n + 1))


def coverage_simulation(
    n: int,
    alpha: float = 0.05,
    trials: int = 2000,
    test_size: int = 2000,
    seed: int = 0,
    distribution: str = "lognormal",
) -> dict:
    """Verifie empiriquement la garantie FPR <= alpha sur des donnees simulees.

    Utile pour le test de couverture demande par le sujet (et pour la figure
    "garantie en pratique"). Les scores sont tires d'une distribution continue
    et echangeable entre calibration et test.
    """
    rng = np.random.default_rng(seed)
    if distribution == "lognormal":
        draw = lambda size: rng.lognormal(size=size)
    elif distribution == "normal":
        draw = lambda size: rng.normal(size=size)
    elif distribution == "gamma":
        draw = lambda size: rng.gamma(shape=2.0, size=size)
    else:
        raise ValueError(f"Distribution inconnue : {distribution}")

    fprs = np.empty(trials)
    for i in range(trials):
        cal = draw(n)
        test = draw(test_size)
        threshold = conformal_threshold(cal, alpha)
        fprs[i] = float((test > threshold).mean())

    return {
        "n": int(n),
        "alpha": float(alpha),
        "trials": int(trials),
        "fpr_mean": float(fprs.mean()),
        "fpr_std": float(fprs.std()),
        "fpr_q95": float(np.quantile(fprs, 0.95)),
        "fpr_max": float(fprs.max()),
        "guarantee": bool(has_guarantee(n, alpha)),
        "coverage_ok": bool(fprs.mean() <= alpha + 0.01),
    }
