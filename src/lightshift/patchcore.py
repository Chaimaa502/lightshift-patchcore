"""PatchCore simplifie et correct.

- Backbone WideResNet-50-2 pre-entraine ImageNet.
- Caracteristiques layer2 (512 canaux) + layer3 (1024 canaux), moyennees 3x3,
  layer3 redimensionnee sur la grille de layer2, puis CONCATENEES (1536 canaux).
- Banque memoire : coreset k-center glouton sur une projection aleatoire 128-d.
- Score image : maximum de la carte de distance au plus proche voisin
  (ou reweighting softmax, option `score_mode="reweight"` du papier PatchCore).

Le modele ne s'entraine pas : `fit` construit la banque memoire.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.transforms.functional import gaussian_blur

from .alignment import RunningStats
from .data import imagenet_normalize


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def greedy_coreset(
    feats: torch.Tensor,
    m: int,
    device: str | torch.device = "cpu",
    seed: int = 0,
    proj_dim: int = 128,
) -> torch.Tensor:
    """Selection k-center gloutonne sur une projection aleatoire.

    Complexite O(m * N) : sur CPU, utiliser un petit ratio (0.01) pour les tests.
    """
    if m <= 0:
        raise ValueError("m doit etre > 0")
    if m >= len(feats):
        return feats

    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(feats.shape[1], proj_dim, generator=generator) / proj_dim**0.5
    z = (feats.to(device) @ projection.to(device)).float()

    first = int(torch.randint(len(z), (1,), generator=generator))
    idx = [first]
    min_dist = (z - z[first]).norm(dim=1)

    for _ in range(m - 1):
        i = int(min_dist.argmax())
        idx.append(i)
        distance = torch.cdist(z[i : i + 1], z).squeeze(0)
        min_dist = torch.minimum(min_dist, distance)

    return feats[idx]


def nn_dist(query: torch.Tensor, bank: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """Distance de chaque patch de query a son plus proche voisin dans bank.

    torch.cdist est approche (astuce produit matriciel) : l'erreur relative est
    de l'ordre de 1e-3, sans effet sur le classement des images.
    """
    out = []
    for start in range(0, len(query), chunk):
        distances = torch.cdist(query[start : start + chunk], bank)
        out.append(distances.min(dim=1).values)
    return torch.cat(out)


def drift(src: dict, tgt: dict) -> dict:
    """Derive des statistiques de canal entre source et cible, par couche.

    = ecart moyen des moyennes (en ecarts-types source) + ecart moyen des
      log-ecarts-types.
    """
    out = {}
    for key in src:
        mean_gap = (
            (tgt[key].mean - src[key].mean).abs() / src[key].std.clamp(min=1e-12)
        ).mean()
        std_gap = torch.log(tgt[key].std / src[key].std.clamp(min=1e-12)).abs().mean()
        out[key] = float(mean_gap + std_gap)
    return out


# ---------------------------------------------------------------------------
# Extraction de caracteristiques
# ---------------------------------------------------------------------------
class FeatureExtractor:
    """WideResNet-50-2 jusqu'a layer2 / layer3, gele."""

    CHANNELS = {"layer2": 512, "layer3": 1024}

    def __init__(
        self,
        device: str | torch.device = "cpu",
        pretrained: bool = True,
        layers: tuple[str, ...] | list[str] = ("layer2", "layer3"),
    ):
        layers = list(layers)
        if not layers or not set(layers) <= {"layer2", "layer3"}:
            raise ValueError("layers doit etre un sous-ensemble non vide de {layer2, layer3}")

        self.device = torch.device(device)
        self.layers = layers
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = wide_resnet50_2(weights=weights).eval().to(self.device)
        for param in self.net.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def maps(self, x: torch.Tensor) -> dict:
        """Cartes de caracteristiques demandees. x deja normalise ImageNet."""
        n = self.net
        x = x.to(self.device)
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        l1 = n.layer1(x)
        l2 = n.layer2(l1)

        out = {}
        if "layer2" in self.layers:
            out["layer2"] = l2
        if "layer3" in self.layers:
            out["layer3"] = n.layer3(l2)
        return out

    def patches(self, maps: dict) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Cartes -> vecteurs de patchs (B*H*W, C) et forme (B, H, W)."""
        target_size = maps[self.layers[0]].shape[-2:]
        feats = []
        for name in self.layers:
            m = F.avg_pool2d(maps[name], 3, 1, 1)
            if m.shape[-2:] != target_size:
                m = F.interpolate(m, size=target_size, mode="bilinear", align_corners=False)
            feats.append(m)

        f = torch.cat(feats, dim=1)
        b, c, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(b * h * w, c), (b, h, w)

    @property
    def channels(self) -> dict:
        return {name: self.CHANNELS[name] for name in self.layers}


# ---------------------------------------------------------------------------
# PatchCore
# ---------------------------------------------------------------------------
class PatchCore:
    def __init__(
        self,
        device: str | torch.device = "cpu",
        pretrained: bool = True,
        layers: tuple[str, ...] | list[str] = ("layer2", "layer3"),
        seed: int = 0,
        score_mode: str = "max",
    ):
        if score_mode not in ("max", "reweight"):
            raise ValueError("score_mode doit etre 'max' ou 'reweight'")
        self.device = torch.device(device)
        self.layers = list(layers)
        self.seed = seed
        self.score_mode = score_mode
        self.pretrained = pretrained
        self.extractor = FeatureExtractor(self.device, pretrained, self.layers)
        self.bank: torch.Tensor | None = None
        self.src: dict | None = None

    # -- raccourcis ---------------------------------------------------------
    @property
    def channels(self) -> dict:
        return self.extractor.channels

    @property
    def bank_size(self) -> int:
        return 0 if self.bank is None else int(len(self.bank))

    def maps(self, x: torch.Tensor) -> dict:
        return self.extractor.maps(x)

    def patches(self, maps: dict):
        return self.extractor.patches(maps)

    # -- construction -------------------------------------------------------
    @torch.no_grad()
    def fit(
        self,
        images: torch.Tensor,
        ratio: float = 0.10,
        bank_size: int | None = None,
        batch_size: int = 16,
    ) -> "PatchCore":
        """Construit la banque memoire et les statistiques source.

        images : (N, 3, H, W) dans [0, 1].
        bank_size : force une taille de banque (utile pour comparer B1 a budget egal).
        """
        if len(images) == 0:
            raise ValueError("images est vide")

        feats = []
        stats = {
            name: RunningStats(self.channels[name], self.device) for name in self.layers
        }

        for start in range(0, len(images), batch_size):
            batch = imagenet_normalize(images[start : start + batch_size].to(self.device))
            maps = self.maps(batch)
            for name in self.layers:
                stats[name].update(maps[name])
            feats.append(self.patches(maps)[0].cpu())

        feats = torch.cat(feats)
        m = bank_size if bank_size is not None else max(1, int(len(feats) * ratio))
        m = min(m, len(feats))
        self.bank = greedy_coreset(feats, m, self.device, self.seed).to(self.device)
        self.src = stats
        return self

    @torch.no_grad()
    def channel_stats(self, images: torch.Tensor, batch_size: int = 16) -> dict:
        """Statistiques par canal d'un lot d'images (ex. normales cibles)."""
        if len(images) == 0:
            raise ValueError("images est vide")
        stats = {
            name: RunningStats(self.channels[name], self.device) for name in self.layers
        }
        for start in range(0, len(images), batch_size):
            batch = imagenet_normalize(images[start : start + batch_size].to(self.device))
            maps = self.maps(batch)
            for name in self.layers:
                stats[name].update(maps[name])
        return stats

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def score(
        self,
        images: torch.Tensor,
        align=None,
        batch_size: int = 16,
        return_maps: bool = False,
    ):
        """Score d'anomalie par image (= max de la carte, ou reweighting).

        align : un Aligner (B2) ou None.
        return_maps=True -> (scores, anomaly_maps) avec cartes (N, H, W).
        """
        if self.bank is None:
            raise RuntimeError("Appeler fit() avant score()")
        if len(images) == 0:
            empty = np.empty(0)
            return (empty, np.empty((0, *images.shape[-2:]))) if return_maps else empty

        height, width = images.shape[-2:]
        scores, anomaly_maps = [], []

        for start in range(0, len(images), batch_size):
            batch = imagenet_normalize(images[start : start + batch_size].to(self.device))
            maps = self.maps(batch)
            if align is not None:
                maps = align(maps)

            feats, (b, h, w) = self.patches(maps)
            distances = nn_dist(feats, self.bank).view(b, h * w)

            if self.score_mode == "reweight":
                max_d = distances.max(dim=1, keepdim=True).values.clamp(min=1e-8)
                weights = torch.softmax(-distances / (max_d * 0.01), dim=1)
                image_scores = (weights * distances).sum(dim=1)
            else:
                image_scores = distances.max(dim=1).values

            scores.append(image_scores.cpu())

            if return_maps:
                amap = F.interpolate(
                    distances.view(b, 1, h, w),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )
                amap = gaussian_blur(amap, kernel_size=33, sigma=4)
                anomaly_maps.append(amap[:, 0].cpu())

        scores = torch.cat(scores).numpy()
        if return_maps:
            return scores, torch.cat(anomaly_maps).numpy()
        return scores

    # -- persistance --------------------------------------------------------
    def state_dict(self) -> dict:
        if self.bank is None or self.src is None:
            raise RuntimeError("Modele non entraine : appeler fit()")
        return {
            "version": 1,
            "bank": self.bank.cpu(),
            "src": {k: v.state_dict() for k, v in self.src.items()},
            "layers": self.layers,
            "channels": self.channels,
            "seed": self.seed,
            "score_mode": self.score_mode,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        return path

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        pretrained: bool = True,
    ) -> "PatchCore":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            device=device,
            pretrained=pretrained,
            layers=payload["layers"],
            seed=payload.get("seed", 0),
            score_mode=payload.get("score_mode", "max"),
        )
        model.bank = payload["bank"].to(device)
        model.src = {
            k: RunningStats.from_state_dict(v, device) for k, v in payload["src"].items()
        }
        return model

    def info(self) -> dict:
        return {
            "layers": self.layers,
            "channels": self.channels,
            "bank_size": self.bank_size,
            "score_mode": self.score_mode,
            "seed": self.seed,
            "device": str(self.device),
        }

    def clone(self, seed: int | None = None) -> "PatchCore":
        """Copie legere qui PARTAGE le reseau gele (evite de recharger WRN50)."""
        other = object.__new__(PatchCore)
        other.device = self.device
        other.layers = list(self.layers)
        other.seed = self.seed if seed is None else int(seed)
        other.score_mode = self.score_mode
        other.pretrained = self.pretrained
        other.extractor = self.extractor
        other.bank = None
        other.src = None
        return other
