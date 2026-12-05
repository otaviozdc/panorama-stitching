"""Composição das imagens warpadas no canvas (Brown & Lowe, seção 6).

Todas as funções recebem listas de arrays do tamanho do canvas inteiro (use
warp.paste_to_canvas): imagens (Hc, Wc, 3) e máscaras/pesos (Hc, Wc).
Os pesos devem ser 0 fora da máscara da imagem correspondente.

Funções: feather_weights, blend_none, blend_linear, max_weight_maps, blend_multiband.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from src.common.types import Image
from src.rendering.pyramid import (collapse, fill_outside, gaussian_pyramid, laplacian_pyramid,
                                   max_levels)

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


def max_weight_maps(weights: Sequence[np.ndarray]) -> list[np.ndarray]:
    """W_max^i(u) = 1 se w_i(u) é o maior peso em u (e > 0), senão 0 (eq. 31 do paper).

    Os mapas particionam a união: cada pixel coberto pertence a exatamente uma imagem.
    Em empates, vence o menor índice (argmax). Retorna float32 (Hc, Wc) por imagem.
    """
    stack = np.stack([np.asarray(w, dtype=np.float32) for w in weights])
    best = np.argmax(stack, axis=0)
    covered = stack.max(axis=0) > 0
    return [((best == i) & covered).astype(np.float32) for i in range(len(weights))]


def blend_multiband(warped: Sequence[Image], weights: Sequence[np.ndarray],
                    n_bands: int = 5) -> Image:
    """Blending multi-banda (Burt & Adelson; Brown & Lowe, seção 6).

    Para cada imagem i: pirâmide Laplaciana L_k^i da imagem e pirâmide Gaussiana G_k^i de
    W_max^i. Banda k do resultado:
        L_k = Σ_i L_k^i · G_k^i / Σ_i G_k^i
    e o panorama é collapse(L) restrito à união das máscaras. Frequências altas trocam de
    imagem numa faixa estreita (sem fantasmas) e frequências baixas numa faixa larga (sem
    degrau de brilho): a Gaussiana de W_max faz o papel do σ crescente do paper.

    Fora da própria máscara, a imagem i é preenchida com o composto linear das outras e,
    fora da união, com uma extrapolação suave (fill_outside). Sem isso, o preto fora da
    máscara vaza para as bandas baixas e escurece as emendas e a borda. Onde Σ G_k = 0
    (longe de tudo), a banda é a média das L_k^i, que ali são todas iguais.
    n_bands é limitado pelo número de níveis que o canvas comporta. Saída float32 em [0, 1].
    """
    _check(warped, weights)
    if n_bands < 1:
        raise ValueError("n_bands deve ser ≥ 1")
    ws = [np.asarray(w, dtype=np.float32) for w in weights]
    masks = [w > 0 for w in ws]
    union = np.logical_or.reduce(masks)
    levels = min(n_bands, max_levels(union.shape, 1))

    base = fill_outside(blend_linear(warped, ws), union)
    num: list[np.ndarray] = []
    den: list[np.ndarray] = []
    lap_sum: list[np.ndarray] = []
    for im, m, wmax in zip(warped, masks, max_weight_maps(ws)):
        filled = np.where(m[..., None] if im.ndim == 3 else m, im, base)
        lap = laplacian_pyramid(filled, levels)
        gw = gaussian_pyramid(wmax, levels)
        for k in range(levels):
            g = gw[k][..., None] if lap[k].ndim == 3 else gw[k]
            if len(num) <= k:
                num.append(lap[k] * g); den.append(gw[k].copy()); lap_sum.append(lap[k].copy())
            else:
                num[k] += lap[k] * g; den[k] += gw[k]; lap_sum[k] += lap[k]

    n = len(warped)
    bands = []
    for k in range(levels):
        d = den[k][..., None] if num[k].ndim == 3 else den[k]
        bands.append(np.where(d > _EPS, num[k] / np.maximum(d, _EPS), lap_sum[k] / n))
    out = collapse(bands)
    out[~union] = 0.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)
