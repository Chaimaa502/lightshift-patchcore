"""Chargement de MVTec AD et decoupage train / cal / test.

Regle d'or : `cal` (normales cibles pour B2/B3) est disjoint de `train` (banque
memoire) et de `test`. Toute violation est une fuite de donnees.

Le decoupage est deterministe (graine fixee) et **stratifie** cote test : on
garde une proportion de chaque type de defaut, sinon un tirage aleatoire peut
supprimer une classe entiere et rendre l'AUROC non calculable.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Listes de fichiers
# ---------------------------------------------------------------------------
def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


def _stratified_indices(labels: list[int] | np.ndarray, max_n: int | None, seed: int) -> list[int]:
    """Sous-echantillon stratifie : garde toutes les classes, proportionnellement.

    - si max_n est None ou >= len(labels), renvoie tous les indices ;
    - chaque classe garde au moins 1 image (si elle existe) ;
    - le total est exactement min(max_n, len(labels)).
    """
    labels = np.asarray(labels)
    n = len(labels)
    if max_n is None or max_n >= n:
        return list(range(n))

    rng = random.Random(seed)
    classes = sorted(set(labels.tolist()))
    counts = {c: int((labels == c).sum()) for c in classes}

    # Quota proportionnel, minimum 1 par classe.
    quota = {c: max(1, int(round(max_n * counts[c] / n))) for c in classes}

    # Ajuste pour ne pas depasser / ne pas sous-utiliser max_n.
    def total() -> int:
        return sum(min(quota[c], counts[c]) for c in classes)

    while total() > max_n:
        # retire 1 a la classe au plus gros quota encore > 1
        candidates = [c for c in classes if quota[c] > 1]
        if not candidates:
            break
        c = max(candidates, key=lambda x: quota[x])
        quota[c] -= 1

    while total() < max_n:
        candidates = [c for c in classes if quota[c] < counts[c]]
        if not candidates:
            break
        # ajoute a la classe qui a le plus d'images non encore prises
        c = max(candidates, key=lambda x: counts[x] - quota[x])
        quota[c] += 1

    chosen: list[int] = []
    for c in classes:
        pool = np.flatnonzero(labels == c).tolist()
        chosen.extend(rng.sample(pool, min(quota[c], len(pool))))
    return sorted(chosen)


# ---------------------------------------------------------------------------
# Decoupage
# ---------------------------------------------------------------------------
def split_category(
    root: str | Path,
    category: str,
    holdout_frac: float = 0.35,
    holdout_max: int = 100,
    seed: int = 0,
    max_test: int | None = None,
    stratify_test: bool = True,
) -> dict:
    """Retourne les chemins d'une categorie MVTec, decoupes en train / cal / test.

    - train : images normales pour construire la banque memoire
    - cal   : images normales mises de cote (statistiques B2, seuil B3)
    - test  : images de test (normales + defauts), labels et masques
    """
    cat = Path(root) / category
    train_dir = cat / "train" / "good"
    test_dir = cat / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Categorie MVTec introuvable : {cat}\n"
            f"Attendu : {train_dir} et {test_dir}"
        )

    train = list_images(train_dir)
    if len(train) < 2:
        raise RuntimeError(f"Pas assez d'images d'entrainement dans {train_dir}")

    rnd = random.Random(seed)
    rnd.shuffle(train)

    n_hold = min(holdout_max, int(round(len(train) * holdout_frac)))
    # Toujours garder au moins 1 image pour la banque.
    n_hold = max(0, min(n_hold, len(train) - 1))
    cal, train = train[:n_hold], train[n_hold:]

    test, labels, masks, defects = [], [], [], []
    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        for path in list_images(defect_dir):
            test.append(path)
            defects.append(defect_dir.name)
            if defect_dir.name == "good":
                labels.append(0)
                masks.append(None)
            else:
                labels.append(1)
                mask = cat / "ground_truth" / defect_dir.name / f"{path.stem}_mask.png"
                masks.append(mask if mask.exists() else None)

    if max_test is not None and max_test < len(test):
        if stratify_test:
            idx = _stratified_indices(labels, max_test, seed)
        else:
            idx = sorted(random.Random(seed).sample(range(len(test)), max_test))
        test = [test[i] for i in idx]
        labels = [labels[i] for i in idx]
        masks = [masks[i] for i in idx]
        defects = [defects[i] for i in idx]

    return {
        "category": category,
        "train": train,
        "cal": cal,
        "test": test,
        "labels": np.asarray(labels, dtype=int),
        "masks": masks,
        "defects": defects,
        "n_train": len(train),
        "n_cal": len(cal),
        "n_test": len(test),
    }


def split_calibration_pool(
    cal: list,
    n_align: int,
    n_cal: int,
    seed: int = 0,
    allow_overlap: bool = False,
) -> tuple[list, list, bool]:
    """Separe le pool de calibration en images B2 (align) et B3 (seuil).

    Retourne (align_images, calib_images, disjoint).

    Si le pool est trop petit :
      - `allow_overlap=False` (defaut) -> ValueError : mieux vaut reduire n_cal
        ou augmenter le holdout que produire une garantie conforme fausse ;
      - `allow_overlap=True` -> chevauchement explicite, `disjoint=False`, a
        documenter dans le rapport.
    """
    n_align = max(0, int(n_align))
    n_cal = max(0, int(n_cal))
    pool = list(cal)

    if n_align + n_cal <= len(pool):
        align = pool[:n_align]
        calib = pool[n_align : n_align + n_cal]
        return align, calib, True

    if not allow_overlap:
        raise ValueError(
            f"Pool de calibration trop petit : {len(pool)} images, "
            f"il en faut {n_align + n_cal} (n_align={n_align}, n_cal={n_cal}). "
            "Augmenter data.holdout_frac / data.holdout_max, reduire n_cal, "
            "ou passer conformal.allow_overlap=true (a documenter)."
        )

    # Chevauchement : on prend les premiers pour chaque role.
    return pool[:n_align], pool[:n_cal], False


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------
def _image_transform(size: int, resize: int):
    return T.Compose([T.Resize(resize), T.CenterCrop(size), T.ToTensor()])


def _mask_transform(size: int, resize: int):
    return T.Compose(
        [
            T.Resize(resize, interpolation=T.InterpolationMode.NEAREST),
            T.CenterCrop(size),
            T.ToTensor(),
        ]
    )


def load_image(path: str | Path, size: int = 224, resize: int = 256) -> torch.Tensor:
    """Une image -> tenseur (3, size, size) dans [0, 1]."""
    tf = _image_transform(size, resize)
    return tf(Image.open(path).convert("RGB"))


def load_images(
    paths: list[Path],
    size: int = 224,
    resize: int = 256,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Liste de chemins -> tenseur (N, 3, size, size) dans [0, 1]."""
    if not paths:
        return torch.empty(0, 3, size, size)
    tf = _image_transform(size, resize)
    images = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths])
    return images.to(device) if device is not None else images


def load_masks(
    mask_paths: list[Path | None],
    size: int = 224,
    resize: int = 256,
) -> np.ndarray:
    """Liste de chemins (None pour une image normale) -> tableau bool (N, H, W)."""
    tf = _mask_transform(size, resize)
    out = []
    for path in mask_paths:
        if path is None:
            out.append(torch.zeros(size, size))
        else:
            out.append((tf(Image.open(path).convert("L"))[0] > 0.5).float())
    return torch.stack(out).numpy().astype(bool)


def image_from_bytes(data: bytes, size: int = 224, resize: int = 256) -> torch.Tensor:
    """Octets (upload HTTP) -> tenseur (3, size, size) dans [0, 1]."""
    tf = _image_transform(size, resize)
    return tf(Image.open(io.BytesIO(data)).convert("RGB"))


def images_from_bytes(items: list[bytes], size: int = 224, resize: int = 256) -> torch.Tensor:
    if not items:
        return torch.empty(0, 3, size, size)
    return torch.stack([image_from_bytes(b, size, resize) for b in items])


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    """(3, H, W) dans [0, 1] -> PIL RGB."""
    array = (x.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(array)


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    """Normalisation ImageNet. A appliquer APRES les decalages d'eclairage."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std
