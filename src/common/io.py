"""Leitura e escrita de imagens. Único lugar do projeto onde acontece a conversão BGR <-> RGB.

Internamente toda imagem é float32 RGB em [0, 1], shape (H, W, 3).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .types import Image


def load_image(path: str | Path) -> Image:
    """Lê uma imagem do disco e devolve float32 RGB em [0, 1].

    Imagens 8 ou 16 bits são divididas pelo máximo do tipo; cinza vira 3 canais
    e o canal alfa (se houver) é descartado.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"não foi possível ler a imagem: {path}")
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    if np.issubdtype(raw.dtype, np.integer):
        img = raw.astype(np.float32) / np.float32(np.iinfo(raw.dtype).max)
    else:
        img = raw.astype(np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.clip(img, 0.0, 1.0)


def load_images(paths: Iterable[str | Path]) -> list[Image]:
    """Lê várias imagens na ordem dada (ver load_image)."""
    return [load_image(p) for p in paths]


def save_image(path: str | Path, img: Image) -> None:
    """Salva uma imagem float RGB em [0, 1] como 8 bits (RGB -> BGR, clip e arredondamento)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    u8 = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(path), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)):
        raise OSError(f"não foi possível salvar a imagem: {path}")
