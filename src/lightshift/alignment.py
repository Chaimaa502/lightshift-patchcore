"""Brique B2 : alignement des statistiques de caracteristiques (par canal).

Les statistiques "source" viennent des images d'entrainement. On recale les
cartes de caracteristiques d'une image de test pour qu'elles ressemblent a la
source.

Variantes :
  - adabn    : moyenne / ecart-type estimes sur k images normales cibles
  - instance : moyenne / ecart-type de l'image elle-meme (0 image cible)
  - coral    : alignement de la covariance entre canaux (k images cibles)
  - identity : aucune transformation (reference / ablation)
"""

from __future__ import annotations

import torch


class RunningStats:
    """Moyenne, ecart-type et covariance par canal, calcules par morceaux."""

    def __init__(self, dim: int, device: str | torch.device = "cpu"):
        self.dim = int(dim)
        self.device = device
        self.n = 0
        self.s = torch.zeros(dim, dtype=torch.float64, device=device)
        self.ss = torch.zeros(dim, dim, dtype=torch.float64, device=device)

    def update(self, maps: torch.Tensor) -> None:
        # maps : (B, C, H, W) -> (B*H*W, C)
        if maps.ndim != 4:
            raise ValueError("maps doit avoir la forme (B, C, H, W)")
        x = maps.permute(0, 2, 3, 1).reshape(-1, maps.shape[1]).double()
        x = x.to(self.device)
        self.n += len(x)
        self.s += x.sum(0)
        self.ss += x.T @ x

    def merge(self, other: "RunningStats") -> "RunningStats":
        self.n += other.n
        self.s += other.s.to(self.device)
        self.ss += other.ss.to(self.device)
        return self

    @property
    def mean(self) -> torch.Tensor:
        return self.s / max(self.n, 1)

    @property
    def cov(self) -> torch.Tensor:
        mean = self.mean
        cov = self.ss / max(self.n, 1) - torch.outer(mean, mean)
        return 0.5 * (cov + cov.T)  # symetrie numerique

    @property
    def std(self) -> torch.Tensor:
        return torch.diag(self.cov).clamp(min=1e-12).sqrt()

    def state_dict(self) -> dict:
        return {"dim": self.dim, "n": self.n, "s": self.s.cpu(), "ss": self.ss.cpu()}

    @classmethod
    def from_state_dict(cls, state: dict, device: str | torch.device = "cpu") -> "RunningStats":
        stats = cls(int(state["dim"]), device)
        stats.n = int(state["n"])
        stats.s = state["s"].to(device=device, dtype=torch.float64)
        stats.ss = state["ss"].to(device=device, dtype=torch.float64)
        return stats


def _mat_pow(cov: torch.Tensor, power: float, eps: float = 1e-3) -> torch.Tensor:
    """Puissance d'une matrice symetrique definie positive (regularisee)."""
    n = cov.shape[0]
    cov = 0.5 * (cov + cov.T)
    trace = torch.trace(cov).clamp(min=1e-12)
    reg = eps * trace / n
    cov = cov + reg * torch.eye(n, dtype=cov.dtype, device=cov.device)

    values, vectors = torch.linalg.eigh(cov)
    # plancher relatif : evite 1/sqrt(0) sur les directions mortes.
    floor = max(1e-12, float(values.max().clamp(min=1e-12)) * 1e-8)
    values = values.clamp(min=floor)
    return (vectors * values**power) @ vectors.T


def target_stats(model, images: torch.Tensor) -> dict:
    """Raccourci : statistiques cibles d'un PatchCore sur des images normales."""
    return model.channel_stats(images)


class Aligner:
    """Objet appelable : aligner(maps) -> maps alignees (meme clefs)."""

    MODES = ("adabn", "instance", "coral", "identity")

    def __init__(self, mode: str, src: dict, tgt: dict | None = None):
        if mode not in self.MODES:
            raise ValueError(f"Mode inconnu : {mode}. Choix : {self.MODES}")
        if mode in ("adabn", "coral") and tgt is None:
            raise ValueError(f"Le mode {mode} exige des statistiques cibles (tgt)")

        self.mode = mode
        self.params = {}
        for key in src:
            d = {
                "ms": src[key].mean.float(),
                "ss": src[key].std.float(),
            }
            if mode in ("adabn", "coral"):
                d["mt"] = tgt[key].mean.float()
                d["st"] = tgt[key].std.float()
            if mode == "coral":
                # A = cov_t^{-1/2} cov_s^{1/2}  =>  cov_sortie ~= cov_s
                d["A"] = (
                    _mat_pow(tgt[key].cov, -0.5) @ _mat_pow(src[key].cov, 0.5)
                ).float()
            self.params[key] = d

    def _align(self, x: torch.Tensor, d: dict) -> torch.Tensor:
        def v(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=x.device, dtype=x.dtype).view(1, -1, 1, 1)

        if self.mode == "identity":
            return x

        if self.mode == "adabn":
            return (x - v(d["mt"])) / v(d["st"]).clamp(min=1e-6) * v(d["ss"]) + v(d["ms"])

        if self.mode == "instance":
            mean = x.mean(dim=(2, 3), keepdim=True)
            std = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
            return (x - mean) / std * v(d["ss"]) + v(d["ms"])

        # coral : (x - mt) @ A + ms
        return torch.einsum("bchw,cd->bdhw", x - v(d["mt"]), d["A"].to(x.device)) + v(d["ms"])

    def __call__(self, maps: dict) -> dict:
        return {key: self._align(x, self.params[key]) for key, x in maps.items()}

    def __repr__(self) -> str:  # pragma: no cover - cosmetique
        return f"Aligner(mode={self.mode!r}, layers={sorted(self.params)})"
