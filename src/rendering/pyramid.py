"""Pirâmides Gaussiana e Laplaciana (Burt & Adelson, 1983), implementadas à mão.

O único recurso do OpenCV usado é a convolução (cv2.filter2D). Subamostragem,
sobreamostragem e montagem das pirâmides são feitas com NumPy.

    G_0 = img,   G_{k+1} = down(G_k) = (g * G_k)[::2, ::2]
    L_k = G_k − up(G_{k+1}),   L_{n−1} = G_{n−1}
    img = L_0 + up(L_1 + up(L_2 + ...))     (reconstrução exata, qualquer up)

Funciona com imagens (H, W, C) e com mapas 2D (H, W), por exemplo pesos de blending.
"""
from __future__ import annotations

import cv2
import numpy as np

_BORDER = cv2.BORDER_REFLECT


def gaussian_kernel_5() -> np.ndarray:
    """Núcleo binomial 1D [1, 4, 6, 4, 1] / 16 (aproximação de uma Gaussiana com σ ≈ 1).

    O filtro 2D é separável: g2 = outer(g, g), com soma 1.
    """
    return np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0


_K2 = np.outer(gaussian_kernel_5(), gaussian_kernel_5()).astype(np.float32)


def _blur(img: np.ndarray) -> np.ndarray:
    """Convolução com o núcleo 5×5 e borda refletida. O núcleo é simétrico, então
    a correlação do filter2D é igual à convolução."""
    src = np.ascontiguousarray(img, dtype=np.float32)
    return cv2.filter2D(src, -1, _K2, borderType=_BORDER)


def pyr_down(img: np.ndarray) -> np.ndarray:
    """Borra e descarta linhas/colunas ímpares: (H, W) → (⌈H/2⌉, ⌈W/2⌉).

    O blur antes da subamostragem é o filtro anti-aliasing. Como o núcleo soma 1,
    uma imagem constante continua constante, inclusive na borda.
    """
    return np.ascontiguousarray(_blur(img)[::2, ::2])


def pyr_up(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Sobreamostra para o shape alvo (H, W) por inserção de zeros e blur normalizado.

    z[::2, ::2] = img (zeros no resto). No interior, blur(z)·4 interpola, porque só
    1/4 das amostras são não nulas. Na borda, a reflexão espelha também os zeros e o
    fator 4 erraria o brilho. Por isso dividimos por blur(e), com e = 1 nas posições
    inseridas (convolução normalizada):
        up = blur(z) / blur(e)
    No interior blur(e) = 1/4 e a fórmula coincide com a de Burt & Adelson. Na borda
    ela preserva constantes. O shape alvo vem do nível de cima, porque com dimensão
    ímpar 2·⌈H/2⌉ ≠ H.
    """
    h, w = int(shape[0]), int(shape[1])
    if img.shape[0] != (h + 1) // 2 or img.shape[1] != (w + 1) // 2:
        raise ValueError(f"pyr_up: {img.shape[:2]} não é o nível abaixo de {(h, w)}")
    z = np.zeros((h, w) + img.shape[2:], dtype=np.float32)
    z[::2, ::2] = img
    e = np.zeros((h, w), dtype=np.float32)
    e[::2, ::2] = 1.0
    num = _blur(z)
    den = _blur(e)                 # denominator > 0 at every pixel: sempre há amostra a ≤ 1 px
    if num.ndim == 3:
        den = den[..., None]
    return num / den


def max_levels(shape: tuple[int, ...], min_size: int = 4) -> int:
    """Maior número de níveis tal que o menor nível ainda tenha lado ≥ min_size.

    Para quando o lado chega a 1: ⌈1/2⌉ = 1, e sem essa condição o laço não terminaria
    com min_size = 1.
    """
    n, s = 1, min(int(shape[0]), int(shape[1]))
    while s > 1 and (s + 1) // 2 >= max(min_size, 1):
        s = (s + 1) // 2
        n += 1
    return n


def gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """[G_0, ..., G_{levels−1}], com G_0 = img (float32) e G_{k+1} = pyr_down(G_k)."""
    if levels < 1:
        raise ValueError("levels deve ser ≥ 1")
    pyr = [np.ascontiguousarray(img, dtype=np.float32)]
    for _ in range(levels - 1):
        pyr.append(pyr_down(pyr[-1]))
    return pyr


def laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """[L_0, ..., L_{levels−1}]: L_k = G_k − pyr_up(G_{k+1}) são as bandas de detalhe,
    e o último nível é o resíduo passa-baixa G_{levels−1}."""
    g = gaussian_pyramid(img, levels)
    lap = [g[k] - pyr_up(g[k + 1], g[k].shape[:2]) for k in range(levels - 1)]
    lap.append(g[-1])
    return lap


def collapse(lap: list[np.ndarray]) -> np.ndarray:
    """Inverte laplacian_pyramid: out = L_{n−1}; para k decrescente, out = L_k + up(out)."""
    out = lap[-1]
    for band in reversed(lap[:-1]):
        out = band + pyr_up(out, band.shape[:2])
    return out


def fill_outside(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Preenche a região fora de mask com uma extrapolação suave da região dentro (push-pull).

    Pirâmides Gaussianas do sinal pré-multiplicado e da máscara:
        P_k = G_k(img · m),   D_k = G_k(m)  (D_k ∈ [0, 1] = fração conhecida)
    No nível mais grosso: est = P/D (ou a média global onde D = 0). Descendo:
        est_k = P_k + (1 − D_k) · up(est_{k+1})
    É a composição "over": onde tudo é conhecido (D = 1) fica o valor original, e onde nada
    é conhecido (D = 0) entra o nível de baixo. Como é uma média convexa, não há overshoot.
    Dentro da máscara, o resultado é exatamente img. Sem nenhum pixel conhecido, devolve zeros.
    """
    m = np.asarray(mask, dtype=bool)
    src = np.ascontiguousarray(img, dtype=np.float32)
    if not m.any():
        return np.zeros_like(src)
    mf = m.astype(np.float32)
    levels = max_levels(m.shape, 1)
    expand = (lambda a: a[..., None]) if src.ndim == 3 else (lambda a: a)
    P = gaussian_pyramid(src * expand(mf), levels)
    D = gaussian_pyramid(mf, levels)

    known = D[-1] > 0
    mean = src[m].mean(axis=0)
    est = np.where(expand(known), P[-1] / expand(np.where(known, D[-1], 1.0)), mean)
    for k in range(levels - 2, -1, -1):
        d = np.clip(D[k], 0.0, 1.0)
        est = P[k] + expand(1.0 - d) * pyr_up(est.astype(np.float32), D[k].shape)
    # nível 0: D = m exatamente, então dentro da máscara est = img (copiamos para garantir)
    est = est.astype(np.float32)
    est[m] = src[m]
    return est
