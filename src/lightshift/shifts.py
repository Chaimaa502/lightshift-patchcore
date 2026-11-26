"""Decalages controles (photometriques et non photometriques) + B1.

x : tenseur (B, 3, H, W) dans [0, 1].
level : 0 = aucun decalage, 1..4 = severite croissante.

Deux familles :
  - PHOTOMETRIC : gamma, brightness, contrast, color_temp, shading.
    C'est le coeur du sujet (ce que B2/B3 doivent corriger).
  - NON_PHOTOMETRIC : flou, bruit, JPEG, perspective, occlusion, basse
    resolution. QR6 : la methode ne doit PAS pretendre corriger ces decalages.

Tout est deterministe a graine fixee : les experiences sont reproductibles.
"""

from __future__ import annotations

import io
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import gaussian_blur
from torchvision.transforms.functional import perspective as tv_perspective

PHOTOMETRIC = ("gamma", "brightness", "contrast", "color_temp", "shading")
NON_PHOTOMETRIC = (
    "gaussian_blur",
    "motion_blur",
    "gaussian_noise",
    "jpeg",
    "perspective",
    "occlusion",
    "low_res",
)
ALL_SHIFTS = PHOTOMETRIC + NON_PHOTOMETRIC

# Parametres par famille et par niveau de severite (1..4).
PARAMS = {
    # photometriques (4 niveaux)
    "gamma": [1.3, 1.7, 2.2, 2.8],        # image de plus en plus sombre
    "brightness": [0.8, 0.6, 0.45, 0.3],  # facteur multiplicatif
    "contrast": [0.8, 0.6, 0.45, 0.3],    # ecrasement autour de la moyenne
    "color_temp": [0.1, 0.2, 0.3, 0.4],   # rouge +, bleu -
    "shading": [0.2, 0.4, 0.6, 0.8],      # degrade d'ombre gauche -> droite
    # non photometriques (3 niveaux utilises, le 4e est accepte)
    "gaussian_blur": [0.8, 1.6, 2.8, 4.0],   # sigma
    "motion_blur": [3, 7, 13, 21],           # longueur du noyau
    "gaussian_noise": [0.02, 0.06, 0.12, 0.20],
    "jpeg": [70, 40, 20, 10],                # qualite JPEG
    "perspective": [0.02, 0.05, 0.10, 0.16], # distorsion relative
    "occlusion": [0.05, 0.12, 0.22, 0.35],   # fraction de l'image masquee
    "low_res": [0.75, 0.5, 0.35, 0.25],      # facteur de resolution
}


def _validate(name: str, level: int) -> float:
    if name not in PARAMS:
        raise ValueError(f"Decalage inconnu : {name}. Choix : {sorted(PARAMS)}")
    if not 1 <= level <= len(PARAMS[name]):
        raise ValueError(f"Niveau {level} invalide pour {name} (1..{len(PARAMS[name])})")
    return float(PARAMS[name][level - 1])


def _generator(seed: int, name: str, level: int) -> torch.Generator:
    # hash() n'est pas stable entre processus : on construit une graine stable.
    stable = (seed * 1_000_003 + level * 1009 + sum(ord(c) for c in name)) % (2**31 - 1)
    return torch.Generator().manual_seed(stable)


# ---------------------------------------------------------------------------
# Photometrique (vectorise)
# ---------------------------------------------------------------------------
def _apply_photometric(x: torch.Tensor, name: str, p: float) -> torch.Tensor:
    if name == "gamma":
        return x.clamp(0, 1) ** p

    if name == "brightness":
        return x * p

    if name == "contrast":
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return mean + (x - mean) * p

    if name == "color_temp":
        gain = torch.tensor([1 + p, 1.0, 1 - p], device=x.device, dtype=x.dtype)
        return x * gain.view(1, 3, 1, 1)

    if name == "shading":
        # Rampe horizontale, identique pour toutes les images du lot.
        ramp = torch.linspace(0, 1, x.shape[-1], device=x.device, dtype=x.dtype)
        return x * (1 - p * ramp.view(1, 1, 1, -1))

    raise ValueError(name)


# ---------------------------------------------------------------------------
# Non photometrique
# ---------------------------------------------------------------------------
def _motion_kernel(length: int, device, dtype) -> torch.Tensor:
    length = int(length) | 1  # impair
    kernel = torch.zeros(length, device=device, dtype=dtype)
    kernel[length // 2] = 1.0
    return kernel.view(1, 1, 1, length)


def _apply_non_photometric(
    x: torch.Tensor, name: str, p: float, seed: int, level: int
) -> torch.Tensor:
    b, c, h, w = x.shape

    if name == "gaussian_blur":
        sigma = float(p)
        k = int(2 * math.ceil(3 * sigma) + 1)
        return gaussian_blur(x, kernel_size=k, sigma=sigma)

    if name == "motion_blur":
        kernel = _motion_kernel(int(p), x.device, x.dtype)
        kernel = kernel.expand(c, 1, 1, -1)
        return F.conv2d(x, kernel, padding=(0, kernel.shape[-1] // 2), groups=c)

    if name == "gaussian_noise":
        gen = _generator(seed, name, level)
        noise = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        return x + float(p) * noise.to(x.device)

    if name == "jpeg":
        # Compression JPEG reelle (PIL), image par image.
        quality = int(p)
        out = []
        for img in x:
            array = (img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(
                np.uint8
            )
            buffer = io.BytesIO()
            Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            decoded = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32) / 255.0
            out.append(torch.from_numpy(decoded).permute(2, 0, 1))
        return torch.stack(out).to(x.device)

    if name == "perspective":
        d = float(p)
        start = [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]]
        end = [
            [d * w, d * h],
            [w - 1.0 - d * w, d * h],
            [w - 1.0 - d * w, h - 1.0 - d * h],
            [d * w, h - 1.0 - d * h],
        ]
        return torch.stack(
            [
                tv_perspective(
                    img,
                    start,
                    end,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                )
                for img in x
            ]
        )

    if name == "occlusion":
        gen = _generator(seed, name, level)
        out = x.clone()
        frac = float(p)
        side = int(round(math.sqrt(frac) * min(h, w)))
        side = max(1, min(side, min(h, w)))
        for i in range(b):
            top = int(torch.randint(0, max(1, h - side + 1), (1,), generator=gen))
            left = int(torch.randint(0, max(1, w - side + 1), (1,), generator=gen))
            out[i, :, top : top + side, left : left + side] = 0.0
        return out

    if name == "low_res":
        scale = float(p)
        small = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
        return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)

    raise ValueError(name)


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------
def apply_shift(x: torch.Tensor, name: str | None, level: int, seed: int = 0) -> torch.Tensor:
    """Applique un decalage a un lot d'images. Ne modifie pas x en place."""
    if level <= 0 or name in (None, "none"):
        return x

    p = _validate(name, level)
    if name in PHOTOMETRIC:
        y = _apply_photometric(x, name, p)
    else:
        y = _apply_non_photometric(x, name, p, seed, level)
    return y.clamp(0, 1)


def apply_condition(x: torch.Tensor, condition: tuple[str, int], seed: int = 0) -> torch.Tensor:
    return apply_shift(x, condition[0], condition[1], seed=seed)


def augment(
    x: torch.Tensor,
    copies: int = 1,
    levels: tuple[int, ...] | list[int] = (1, 2),
    names: list[str] | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Augmentations photometriques pour B1.

    Chaque copie de chaque image recoit une famille et une severite tirees avec
    une graine fixee -> reproductible. B1 ne doit utiliser que du photometrique :
    il modelise un changement d'eclairage, pas un flou ou une occlusion.
    """
    if copies <= 0:
        return x[:0]

    names = [n for n in (names or PHOTOMETRIC) if n in PHOTOMETRIC]
    if not names:
        names = list(PHOTOMETRIC)
    levels = list(levels)
    rnd = random.Random(seed)

    out = []
    for _ in range(copies):
        for i in range(len(x)):
            out.append(apply_shift(x[i : i + 1], rnd.choice(names), rnd.choice(levels), seed))
    return torch.cat(out)


def condition_list(names: list[str], levels: list[int]) -> list[tuple[str, int]]:
    """Eclairage de reference + chaque (decalage, severite)."""
    return [("none", 0)] + [(name, level) for name in names for level in levels]


def shift_family(name: str) -> str:
    if name in PHOTOMETRIC:
        return "photometric"
    if name in NON_PHOTOMETRIC:
        return "non_photometric"
    return "none"
