"""Recorte final: maior retângulo alinhado aos eixos contido na máscara de união.

Programação dinâmica por linha (variante do "histograma por linha"). Ao processar a linha r,
cada coluna c guarda:
    height[c]: número de True consecutivos terminando em (r, c);
    left[c], right[c]: limites [left, right) da coluna-barra de altura height[c], isto é, a
        interseção das corridas de True de todas as linhas r − height + 1 .. r que contêm c.
Atualização (vetorizada sobre as colunas):
    height = (height + 1) se mask[r, c], senão 0
    left   = max(left, início da corrida de True da linha r que contém c)
    right  = min(right, fim da corrida de True da linha r que contém c)
e área = height · (right − left). Por que o máximo dessa área é o ótimo: seja R o maior
retângulo, com última linha r. R não pode crescer para cima, então em alguma coluna c de R
a célula logo acima é False (ou é a borda): ali height[r, c] = altura de R, e [left, right)
dessa coluna contém as colunas de R, logo a área avaliada em (r, c) é ≥ área de R. Custo
O(H·W), com um laço Python só sobre as linhas (cada linha é vetorizada nas colunas).
"""
from __future__ import annotations

import numpy as np


def largest_valid_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Maior retângulo todo True de mask → (y0, y1, x0, x1), semiaberto.

    Máscara vazia → (0, 0, 0, 0). Em empate de área, vale o primeiro encontrado
    (linha de base mais alta, depois coluna mais à esquerda).
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0, 0, 0, 0
    H, W = m.shape
    cols = np.arange(W, dtype=np.int64)
    height = np.zeros(W, np.int64)
    left = np.zeros(W, np.int64)
    right = np.full(W, W, np.int64)
    best_area, best = 0, (0, 0, 0, 0)
    for r in range(H):
        row = m[r]
        height = np.where(row, height + 1, 0)
        # início da corrida de True que contém c = 1 + último False em ≤ c
        run_start = np.maximum.accumulate(np.where(row, 0, cols + 1))
        # fim (exclusivo) da corrida = primeiro False em ≥ c
        run_end = np.minimum.accumulate(np.where(row, W, cols)[::-1])[::-1]
        left = np.where(row, np.maximum(left, run_start), 0)
        right = np.where(row, np.minimum(right, run_end), W)
        area = height * (right - left)
        c = int(np.argmax(area))
        if area[c] > best_area:
            best_area = int(area[c])
            best = (r + 1 - int(height[c]), r + 1, int(left[c]), int(right[c]))
    return best
