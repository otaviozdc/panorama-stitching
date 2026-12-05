"""Compensação de ganho (Brown & Lowe, seção 5).

Cada imagem i recebe um ganho g_i que minimiza
    e = ½ Σ_i Σ_j N_ij [ (g_i Ī_ij − g_j Ī_ji)² / σ_N² + (1 − g_i)² / σ_g² ]
onde N_ij é o número de pixels na sobreposição de i e j e Ī_ij é a intensidade média da
imagem i nessa sobreposição. O primeiro termo iguala o brilho nas sobreposições, e o prior
mantém os ganhos perto de 1 (sem ele, g = 0 seria solução). ∂e/∂g_i = 0 dá o sistema n×n
    Σ_{j≠i} N_ij [ (2 Ī_ij²/σ_N² + 1/σ_g²) g_i − (2 Ī_ij Ī_ji/σ_N²) g_j ] = Σ_{j≠i} N_ij / σ_g²
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from src.common.types import Image

# Luminância Rec. 601. Como o ganho multiplica os 3 canais igualmente, qualquer combinação
# linear dos canais serve para estimá-lo.
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def overlap_stats(warped: Sequence[Image], masks: Sequence[np.ndarray],
                  per_channel: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """N (n×n) = pixels em mask_i ∧ mask_j (diagonal 0); I[i, j] = média da imagem i ali.

    Recebe arrays do canvas inteiro. Com per_channel=False usa a luminância e I tem shape
    (n, n). Com per_channel=True, I tem shape (n, n, C). Pares sem sobreposição ficam com
    I = 0, o que não importa porque são multiplicados por N_ij = 0.
    """
    if len(warped) != len(masks):
        raise ValueError(f"{len(warped)} imagens para {len(masks)} máscaras")
    n = len(warped)
    vals = [im if per_channel else (im @ _LUMA if im.ndim == 3 else im) for im in warped]
    ms = [np.asarray(m, dtype=bool) for m in masks]
    N = np.zeros((n, n))
    I = np.zeros((n, n) + (vals[0].shape[2:] if per_channel else ()))
    for i in range(n):
        for j in range(i + 1, n):
            ov = ms[i] & ms[j]
            c = int(ov.sum())
            if c == 0:
                continue
            N[i, j] = N[j, i] = c
            I[i, j] = vals[i][ov].mean(axis=0, dtype=np.float64)
            I[j, i] = vals[j][ov].mean(axis=0, dtype=np.float64)
    return N, I


def solve_gains(N: np.ndarray, I: np.ndarray, sigma_n: float = 10 / 255,
                sigma_g: float = 0.1) -> np.ndarray:
    """Resolve o sistema linear dos ganhos (ver docstring do módulo). Retorna (n,) ou (n, C).

    A_ii = Σ_j N_ij (2 Ī_ij²/σ_N² + 1/σ_g²),  A_ij = −2 N_ij Ī_ij Ī_ji / σ_N²,
    b_i = Σ_j N_ij / σ_g².
    σ_N = 10/255 porque as intensidades estão em [0, 1] (o paper usa 10 em [0, 255]).
    N é dividido pela soma total, o que não muda a solução e melhora o condicionamento.
    Uma imagem sem nenhuma sobreposição zera a linha inteira (o prior também é ponderado
    por N_ij), e a matriz ficaria singular. Por isso, nesse caso, a linha vira g_i = 1.
    """
    I = np.asarray(I, dtype=np.float64)
    if I.ndim == 3:
        return np.stack([solve_gains(N, I[..., c], sigma_n, sigma_g)
                         for c in range(I.shape[2])], axis=1)
    N = np.array(N, dtype=np.float64)
    np.fill_diagonal(N, 0.0)
    n = N.shape[0]
    total = N.sum()
    if total == 0:
        return np.ones(n)
    N /= total
    sn2, sg2 = sigma_n ** 2, sigma_g ** 2
    A = -2.0 * N * I * I.T / sn2
    A[np.diag_indices(n)] = (N * (2.0 * I ** 2 / sn2 + 1.0 / sg2)).sum(axis=1)
    b = N.sum(axis=1) / sg2
    isolated = N.sum(axis=1) == 0
    A[isolated] = 0.0
    A[isolated, isolated] = 1.0
    b[isolated] = 1.0
    return np.linalg.solve(A, b)


def apply_gains(warped: Sequence[Image], gains: np.ndarray) -> list[Image]:
    """I_i ← clip(g_i · I_i, 0, 1). gains com shape (n,) ou (n, C). Não altera a entrada."""
    g = np.asarray(gains, dtype=np.float32)
    return [np.clip(im * g[i], 0.0, 1.0).astype(np.float32) for i, im in enumerate(warped)]
