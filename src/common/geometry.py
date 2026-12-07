"""Utilitários de geometria projetiva (contrato congelado, usado por A e B).

Um ponto (x, y) em coordenadas homogêneas é (x, y, 1); a homografia age como
p' ~ H · p e volta ao plano dividindo por w = p'[2].
"""
from __future__ import annotations

import numpy as np

from .types import Homography, Points


def to_homogeneous(p: Points) -> np.ndarray:        # shape (N, 2) maps to (3, N)
    """(N, 2) em (x, y) -> (3, N) com a última linha igual a 1."""
    return np.vstack([p.T, np.ones(len(p))])


def from_homogeneous(ph: np.ndarray) -> Points:     # shape (3, N) maps to (N, 2)
    """(3, N) -> (N, 2) dividindo (x, y) por w; |w| < 1e-12 vira 1e-12 (evita divisão por zero)."""
    w = ph[2]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)       # evita divisão por zero
    return (ph[:2] / w).T


def apply_h(H: Homography, p: Points) -> Points:
    """Aplica H a pontos (N, 2): p' = dehom(H · hom(p))."""
    return from_homogeneous(H @ to_homogeneous(p))
