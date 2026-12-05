"""Cálculo do canvas do panorama.

O referencial do panorama (onde vivem as H_i) pode ter coordenadas negativas. Aqui se acha
a bounding box de todas as imagens projetadas e uma translação inteira T que leva essa caixa
para começar em (0, 0). As homografias finais para o canvas são T · H_i.

Convenção de pixel: o pixel (col, lin) tem centro na coordenada inteira (x, y) = (col, lin);
uma imagem W×H ocupa x ∈ [0, W−1], y ∈ [0, H−1].
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from src.common.geometry import from_homogeneous, to_homogeneous
from src.common.types import Homography, Points

# Abaixo disso o w de um canto projetado é tratado como "no infinito / atrás da câmera".
_W_EPS = 1e-8


def image_corners(shape: tuple[int, ...]) -> Points:
    """4 cantos (x, y) de uma imagem de shape (H, W[, C]) nos centros dos pixels extremos.

    Ordem: (0,0), (W−1,0), (W−1,H−1), (0,H−1).
    """
    h, w = int(shape[0]), int(shape[1])
    return np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
                    dtype=np.float64)


def project_corners(shape: tuple[int, ...], H: Homography) -> Points:
    """Projeta os 4 cantos com H e valida o sinal de w.

    Como w = h₃ᵀ·(x, y, 1) é afim em (x, y), w > 0 nos 4 cantos garante w > 0 na imagem
    inteira (combinação convexa). w ≤ 0 em algum canto = ponto no/atrás do horizonte,
    sintoma de homografia errada.
    """
    ph = np.asarray(H, dtype=np.float64) @ to_homogeneous(image_corners(shape))
    if not np.all(np.isfinite(ph)):
        raise ValueError("homografia com valores não finitos")
    if np.any(ph[2] <= _W_EPS):
        raise ValueError(
            f"canto projetado com w ≤ 0 (w = {ph[2].round(6).tolist()}): a homografia leva "
            "parte da imagem para o infinito/atrás da câmera — provável H errada")
    return from_homogeneous(ph)


def compute_canvas(shapes: Sequence[tuple[int, ...]], Hs: Sequence[Homography | None],
                   max_px: int = 40_000_000) -> tuple[Homography, tuple[int, int]]:
    """Bounding box global das imagens projetadas → (T_offset, (H_canvas, W_canvas)).

    x_min = floor(min x), x_max = ceil(max x) (idem y) sobre os cantos de todas as imagens;
    T = [[1,0,−x_min],[0,1,−y_min],[0,0,1]] (translação inteira, para que H = identidade
    mantenha a grade de pixels alinhada e o warp seja exato);
    tamanho = (y_max − y_min + 1, x_max − x_min + 1) (o +1 conta o pixel do canto).
    Entradas com H = None (imagem fora do panorama) são ignoradas.
    """
    if len(shapes) != len(Hs):
        raise ValueError(f"{len(shapes)} shapes para {len(Hs)} homografias")
    pts = [project_corners(s, H) for s, H in zip(shapes, Hs) if H is not None]
    if not pts:
        raise ValueError("nenhuma homografia válida para montar o canvas")
    allp = np.vstack(pts)
    x_min, y_min = np.floor(allp.min(axis=0))
    x_max, y_max = np.ceil(allp.max(axis=0))
    width = int(x_max - x_min) + 1
    height = int(y_max - y_min) + 1
    if width * height > max_px:
        raise ValueError(
            f"canvas de {height}×{width} = {width * height / 1e6:.1f} Mpx excede max_px = "
            f"{max_px / 1e6:.1f} Mpx; provável homografia quase degenerada (ou panorama muito "
            "largo: reduza as imagens, use referência central ou projeção cilíndrica)")
    T = np.array([[1.0, 0.0, -x_min], [0.0, 1.0, -y_min], [0.0, 0.0, 1.0]])
    return T, (height, width)


def to_canvas(Hs: Sequence[Homography | None], T: Homography) -> list[Homography | None]:
    """H_canvas_i = T · H_i, renormalizada para H[2, 2] = 1 (None passa direto)."""
    out: list[Homography | None] = []
    for H in Hs:
        if H is None:
            out.append(None)
            continue
        Hc = np.asarray(T, dtype=np.float64) @ np.asarray(H, dtype=np.float64)
        out.append(Hc / Hc[2, 2])
    return out
