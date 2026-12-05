"""Composição das imagens warpadas no canvas (Brown & Lowe, seção 6).

Todas as funções recebem listas de arrays do tamanho do canvas inteiro (use
warp.paste_to_canvas): imagens (Hc, Wc, 3) e máscaras/pesos (Hc, Wc).
Os pesos devem ser 0 fora da máscara da imagem correspondente.

Fase 2: feather_weights, blend_none, blend_linear.
Fase 3 (a fazer): max_weight_maps, blend_multiband.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from src.common.types import Image

_EPS = 1e-8


def feather_weights(shape: tuple[int, ...]) -> np.ndarray:
    """Peso de feathering w(x)·w(y): 1 no centro, decai linearmente a 0 na borda da imagem.

    w(x) = 1 − |x − c_x| / (W/2), com c_x = (W−1)/2. A "borda" é a aresta geométrica da
    imagem (x = −0.5 e x = W−0.5, metade de pixel além do centro do pixel extremo). Assim
    os pixels da borda têm peso 1/W > 0 em vez de exatamente 0. Com 0 exato, uma região
    coberta só pela borda de uma imagem ficaria com Σw = 0 e viraria um buraco no
    blend linear. Retorna float32 (H, W).
    """
    h, w = int(shape[0]), int(shape[1])
    wx = 1.0 - np.abs(np.arange(w) - (w - 1) / 2.0) / (w / 2.0)
    wy = 1.0 - np.abs(np.arange(h) - (h - 1) / 2.0) / (h / 2.0)
    return np.outer(wy, wx).astype(np.float32)


def _check(warped: Sequence[Image], maps: Sequence[np.ndarray]) -> None:
    if len(warped) == 0 or len(warped) != len(maps):
        raise ValueError(f"{len(warped)} imagens para {len(maps)} máscaras/pesos")
    shape = warped[0].shape[:2]
    for im, m in zip(warped, maps):
        if im.shape[:2] != shape or m.shape != shape:
            raise ValueError("todas as imagens e máscaras devem ter o shape do canvas")


def blend_none(warped: Sequence[Image], masks: Sequence[np.ndarray]) -> Image:
    """Sem blending (baseline): cada imagem sobrescreve as anteriores onde a máscara vale.
    A última da lista fica por cima. As emendas e as diferenças de exposição ficam
    visíveis."""
    _check(warped, masks)
    out = np.zeros_like(warped[0], dtype=np.float32)
    for im, m in zip(warped, masks):
        m = m.astype(bool)
        out[m] = im[m]
    return out


def blend_linear(warped: Sequence[Image], weights: Sequence[np.ndarray]) -> Image:
    """Média ponderada (eq. 30 do paper): I(u) = Σ_i w_i(u)·I_i(u) / Σ_i w_i(u).

    Onde nenhuma imagem cobre (Σw = 0) o resultado é 0. Usamos Σw ≥ 1e-8 no denominador
    para não dividir por zero. Suaviza emendas e diferenças de brilho de baixa
    frequência, mas borra detalhes onde há desalinhamento pequeno (fantasmas).
    """
    _check(warped, weights)
    num = np.zeros_like(warped[0], dtype=np.float32)
    den = np.zeros(warped[0].shape[:2], dtype=np.float32)
    for im, w in zip(warped, weights):
        w = np.asarray(w, dtype=np.float32)
        num += im * (w[..., None] if im.ndim == 3 else w)
        den += w
    covered = den > 0
    den = np.maximum(den, _EPS)
    out = num / (den[..., None] if num.ndim == 3 else den)
    out[~covered] = 0.0
    return out
