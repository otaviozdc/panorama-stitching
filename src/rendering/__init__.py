"""Parte B — Renderização: canvas, warping, gain compensation, blending e crop.

Função pública (assinatura congelada no contrato):
    render(result, *, blend, gain, n_bands, projection, crop, max_canvas_px) -> Image
"""
from __future__ import annotations

import time
from typing import Callable, Literal

import numpy as np

from src.common.types import BlendMode, Image, RegistrationResult
from src.rendering.blending import blend_linear, blend_multiband, blend_none, feather_weights
from src.rendering.canvas import compute_canvas, to_canvas
from src.rendering.crop import largest_valid_rectangle
from src.rendering.gain import apply_gains, overlap_stats, solve_gains
from src.rendering.warp import paste_to_canvas, warp_image

__all__ = ["render", "prepare_canvas"]


def prepare_canvas(result: RegistrationResult, max_canvas_px: int = 40_000_000
                   ) -> tuple[np.ndarray, tuple[int, int], list[Image], list[np.ndarray],
                              list[np.ndarray]]:
    """Canvas + warp de cada imagem com H ≠ None.

    Retorna (T_offset, shape, warped, masks, weights), tudo do tamanho do canvas. Os pesos
    são o feathering warpado junto com a imagem e zerados fora da máscara. Exposto para
    experimentos (ablações de gain e blending sem refazer o warp).
    """
    idx = [i for i, H in enumerate(result.homographies) if H is not None]
    if not idx:
        raise ValueError("nenhuma imagem com homografia: nada para renderizar")
    images = [result.images[i] for i in idx]
    Hs = [result.homographies[i] for i in idx]
    T, shape = compute_canvas([im.shape for im in images], Hs, max_px=max_canvas_px)
    warped, masks, weights = [], [], []
    for im, Hc in zip(images, to_canvas(Hs, T)):
        w_img, m = paste_to_canvas(*warp_image(im, Hc, shape), shape)
        w_feat, _ = paste_to_canvas(*warp_image(feather_weights(im.shape), Hc, shape), shape)
        warped.append(w_img)
        masks.append(m)
        weights.append(w_feat * m)
    return T, shape, warped, masks, weights


def render(result: RegistrationResult, *, blend: BlendMode = "multiband", gain: bool = True,
           n_bands: int = 5, projection: Literal["planar", "cylindrical"] = "planar",
           crop: bool = True, max_canvas_px: int = 40_000_000,
           log: Callable[[str], None] | None = None) -> Image:
    """Pipeline da Parte B: canvas → warp → gain → blending → crop.

    1. Canvas: bbox das imagens projetadas por H_i e offset T (imagens com H = None saem).
    2. Warp inverso bilinear de cada imagem e do seu peso de feathering.
    3. Gain (opcional): ganhos g_i por mínimos quadrados nas sobreposições (paper, seção 5).
    4. Blending: "none" | "linear" (eq. 30) | "multiband" (n_bands níveis, seção 6).
    5. Crop (opcional): maior retângulo dentro da união das máscaras.
    log (extra, opcional) recebe uma linha com o tempo de cada etapa.
    """
    if projection != "planar":
        raise NotImplementedError(
            "projeção cilíndrica precisa ser aplicada às imagens ANTES do registro (Parte A), "
            "porque as homografias dependem dela; combinar a ordem no main.py com o Aluno A")
    if blend not in ("none", "linear", "multiband"):
        raise ValueError(f"blend inválido: {blend!r} (use 'none', 'linear' ou 'multiband')")
    say = log or (lambda _msg: None)

    t = time.perf_counter()
    _, shape, warped, masks, weights = prepare_canvas(result, max_canvas_px)
    say(f"warp: {len(warped)} imagens, canvas {shape[0]}×{shape[1]} "
        f"({time.perf_counter() - t:.2f}s)")

    if gain:
        t = time.perf_counter()
        N, I = overlap_stats(warped, masks)
        g = solve_gains(N, I)
        warped = apply_gains(warped, g)
        say(f"gain: g = {np.round(g, 3).tolist()} ({time.perf_counter() - t:.2f}s)")

    t = time.perf_counter()
    if blend == "none":
        out = blend_none(warped, masks)
    elif blend == "linear":
        out = blend_linear(warped, weights)
    else:
        out = blend_multiband(warped, weights, n_bands=n_bands)
    say(f"blend {blend}: ({time.perf_counter() - t:.2f}s)")

    if crop:
        t = time.perf_counter()
        y0, y1, x0, x1 = largest_valid_rectangle(np.logical_or.reduce(masks))
        out = out[y0:y1, x0:x1]
        say(f"crop: {y1 - y0}×{x1 - x0} ({time.perf_counter() - t:.2f}s)")
    return np.ascontiguousarray(out, dtype=np.float32)
