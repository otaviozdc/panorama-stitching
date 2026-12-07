"""Warping inverso com interpolação bilinear, implementado só com NumPy.

Para cada pixel (u, v) do canvas buscamos de onde ele vem na imagem fonte:
    (x, y, w)ᵀ = H⁻¹ · (u, v, 1)ᵀ,   x_src = x / w,   y_src = y / w
e amostramos a imagem nesse ponto não inteiro por interpolação bilinear. O warping inverso
(e não o direto) garante que todo pixel do canvas recebe exatamente um valor, sem buracos.
"""
from __future__ import annotations

import numpy as np

from src.common.types import Homography, Image
from src.rendering.canvas import project_corners

# tolerância para aceitar coordenadas que caem "quase" na borda (erro de arredondamento
# de H⁻¹·H faz x = −1e−13 num pixel que deveria ser x = 0)
_EDGE_TOL = 1e-6
_W_EPS = 1e-8

BBox = tuple[int, int, int, int]  # shape (y0, y1, x0, x1), intervalo semiaberto [y0, y1) × [x0, x1)


def bilinear_sample(img: Image, x: np.ndarray, y: np.ndarray) -> tuple[Image, np.ndarray]:
    """Amostra img em coordenadas reais (x, y) = (coluna, linha) por interpolação bilinear.

    Com x0 = ⌊x⌋, fx = x − x0 (idem y):
        I(x, y) = (1−fx)(1−fy)·I[y0, x0] + fx(1−fy)·I[y0, x0+1]
                + (1−fx)fy·I[y0+1, x0] + fx·fy·I[y0+1, x0+1]
    Válido (máscara) se 0 ≤ x ≤ W−1 e 0 ≤ y ≤ H−1 (com tolerância _EDGE_TOL) e finito.
    Na última coluna/linha x0 é limitado a W−2, então fx = 1 e x0+1 = W−1 não sai da imagem.
    Fora da máscara o valor devolvido é 0.

    Retorna (valores com shape x.shape + (C,) float32, máscara bool com shape x.shape).
    """
    h, w = img.shape[:2]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = (np.isfinite(x) & np.isfinite(y)
            & (x >= -_EDGE_TOL) & (x <= w - 1 + _EDGE_TOL)
            & (y >= -_EDGE_TOL) & (y <= h - 1 + _EDGE_TOL))
    # coordenadas inválidas viram 0 só para indexar sem erro; o resultado é zerado depois
    xc = np.clip(np.where(mask, x, 0.0), 0.0, w - 1)
    yc = np.clip(np.where(mask, y, 0.0), 0.0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.intp), max(w - 2, 0))
    y0 = np.minimum(np.floor(yc).astype(np.intp), max(h - 2, 0))
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xc - x0).astype(np.float32)[..., None]
    fy = (yc - y0).astype(np.float32)[..., None]

    src = img if img.ndim == 3 else img[..., None]
    top = src[y0, x0] * (1 - fx) + src[y0, x1] * fx       # indexação img[linha, coluna]
    bot = src[y1, x0] * (1 - fx) + src[y1, x1] * fx
    out = (top * (1 - fy) + bot * fy).astype(np.float32, copy=False)
    out[~mask] = 0.0
    if img.ndim == 2:
        out = out[..., 0]
    return out, mask


def warp_bbox(shape: tuple[int, ...], H_canvas: Homography,
              canvas_shape: tuple[int, int]) -> BBox:
    """Caixa (y0, y1, x0, x1) semiaberta, recortada ao canvas, que contém a imagem projetada.

    Usa floor(min + tol) e ceil(max − tol): um canto em 29.9999999 conta como 30 (a máscara
    da bilinear tem a mesma tolerância), evitando uma linha/coluna vazia a mais.
    """
    pts = project_corners(shape, H_canvas)
    ch, cw = canvas_shape
    x0 = max(int(np.floor(pts[:, 0].min() + _EDGE_TOL)), 0)
    x1 = min(int(np.ceil(pts[:, 0].max() - _EDGE_TOL)) + 1, cw)
    y0 = max(int(np.floor(pts[:, 1].min() + _EDGE_TOL)), 0)
    y1 = min(int(np.ceil(pts[:, 1].max() - _EDGE_TOL)) + 1, ch)
    return y0, max(y1, y0), x0, max(x1, x0)


def warp_image(img: Image, H_canvas: Homography, canvas_shape: tuple[int, int],
               max_chunk_px: int = 4_000_000) -> tuple[Image, np.ndarray, BBox]:
    """Warping inverso de img para o canvas, só dentro da bbox da imagem projetada.

    Para (u, v) na bbox: (x, y) = dehom(H_canvas⁻¹ · (u, v, 1)), depois bilinear_sample.
    Pixels com w ≤ 0 na transformação inversa (pontos "atrás" da imagem, que cairiam
    espelhados dentro dela) são marcados inválidos. As coordenadas são float64 (em canvas
    largos float32 erra frações de pixel) e a grade é processada em faixas de linhas com
    no máximo ~max_chunk_px pixels para limitar memória.

    Retorna (warped (bh, bw, C) float32, mask (bh, bw) bool, bbox (y0, y1, x0, x1)).
    Use paste_to_canvas para levar o resultado ao canvas inteiro.
    """
    y0, y1, x0, x1 = bbox = warp_bbox(img.shape, H_canvas, canvas_shape)
    bh, bw = y1 - y0, x1 - x0
    channels = img.shape[2:] if img.ndim == 3 else ()
    warped = np.zeros((bh, bw) + channels, dtype=np.float32)
    mask = np.zeros((bh, bw), dtype=bool)
    if bh == 0 or bw == 0:
        return warped, mask, bbox

    Hinv = np.linalg.inv(np.asarray(H_canvas, dtype=np.float64))
    u = np.arange(x0, x1, dtype=np.float64)[None, :]                  # temporary block shape is (1, bw)
    rows_per_chunk = max(1, max_chunk_px // bw)
    for r0 in range(0, bh, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, bh)
        v = np.arange(y0 + r0, y0 + r1, dtype=np.float64)[:, None]   # temporary block shape is (rows, 1)
        # h⁻¹ · (u, v, 1) por broadcasting, sem montar a matriz (3, N) inteira
        xs = Hinv[0, 0] * u + Hinv[0, 1] * v + Hinv[0, 2]
        ys = Hinv[1, 0] * u + Hinv[1, 1] * v + Hinv[1, 2]
        ws = Hinv[2, 0] * u + Hinv[2, 1] * v + Hinv[2, 2]
        front = ws > _W_EPS
        ws_safe = np.where(front, ws, 1.0)
        xs = np.where(front, xs / ws_safe, np.nan)                    # naN => fora da máscara
        ys = np.where(front, ys / ws_safe, np.nan)
        vals, m = bilinear_sample(img, xs, ys)
        warped[r0:r1] = vals
        mask[r0:r1] = m
    return warped, mask, bbox


def paste_to_canvas(warped: Image, mask: np.ndarray, bbox: BBox,
                    canvas_shape: tuple[int, int]) -> tuple[Image, np.ndarray]:
    """Coloca o recorte (warped, mask) na posição bbox de um canvas zerado do tamanho dado."""
    y0, y1, x0, x1 = bbox
    full = np.zeros(tuple(canvas_shape) + warped.shape[2:], dtype=warped.dtype)
    full_mask = np.zeros(tuple(canvas_shape), dtype=bool)
    full[y0:y1, x0:x1] = warped
    full_mask[y0:y1, x0:x1] = mask
    return full, full_mask
