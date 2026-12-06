"""Matching de descritores MOPS por distância euclidiana e teste de razão."""
from __future__ import annotations

import numpy as np

from src.common.types import Features


def pairwise_sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matriz de distâncias euclidianas ao quadrado, sem tensor de diferenças 3D."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("descritores devem ser matrizes (N,D) com o mesmo D")
    aa = np.einsum("ij,ij->i", a, a)[:, None]
    bb = np.einsum("ij,ij->i", b, b)[None, :]
    return np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)


def _nearest_two(a: np.ndarray, b: np.ndarray, block_size: int = 256,
                 need_reverse: bool = True
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dois vizinhos mais próximos de cada linha de a, calculados em blocos."""
    n = len(a)
    indices = np.full((n, 2), -1, dtype=np.intp)
    distances = np.full((n, 2), np.inf, dtype=np.float32)
    if len(b) < 2 or n == 0:
        return indices, distances, np.empty(0, dtype=np.intp)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        d = pairwise_sqdist(a[start:end], b)
        nearest = np.argpartition(d, kth=1, axis=1)[:, :2]
        rows = np.arange(end - start)[:, None]
        order = np.argsort(d[rows, nearest], axis=1)
        nearest = nearest[rows, order]
        indices[start:end] = nearest
        distances[start:end] = d[rows, nearest]
    reverse = np.full(len(b), -1, dtype=np.intp)
    if need_reverse:
        for start in range(0, len(b), block_size):
            end = min(start + block_size, len(b))
            reverse[start:end] = np.argmin(pairwise_sqdist(b[start:end], a), axis=1)
    return indices, distances, reverse


def match_ratio(da: np.ndarray, db: np.ndarray, ratio: float = 0.8,
                cross_check: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Matches (índices em da, índices em db) após ratio test e cross-check opcional.

    O ratio é aplicado em distâncias quadradas usando ratio², equivalente ao teste
    euclidiano d1/d2 < ratio.
    """
    a = np.asarray(da, dtype=np.float32)
    b = np.asarray(db, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1:] != b.shape[1:]:
        raise ValueError("descritores devem ter shape (N,D) compatível")
    if not 0 < ratio < 1:
        raise ValueError("ratio deve estar entre 0 e 1")
    if len(a) == 0 or len(b) < 2:
        return np.empty(0, np.intp), np.empty(0, np.intp)
    nearest, dist, reverse = _nearest_two(a, b, need_reverse=cross_check)
    d1, d2 = dist[:, 0], dist[:, 1]
    good = np.isfinite(d1) & (d1 < ratio * ratio * d2)
    ia = np.flatnonzero(good)
    ib = nearest[ia, 0]
    if cross_check and len(ia):
        keep = reverse[ib] == ia
        ia, ib = ia[keep], ib[keep]
    return ia.astype(np.intp, copy=False), ib.astype(np.intp, copy=False)


def candidate_pairs(features: list[Features], m: int = 6) -> list[tuple[int, int]]:
    """Escolhe os pares com mais matches ratio-test; mantém até m vizinhos por imagem.

    O conjunto é a união dos m melhores vizinhos de cada imagem, o que preserva pares
    fortes mesmo quando a ordenação global os colocaria fora dos m primeiros.
    """
    if m <= 0 or len(features) < 2:
        return []
    scores: dict[tuple[int, int], int] = {}
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            a, b = features[i].descriptors, features[j].descriptors
            if len(a) == 0 or len(b) < 2:
                count = 0
            else:
                mi, _ = match_ratio(a, b, ratio=0.8, cross_check=False)
                count = len(mi)
            scores[(i, j)] = count
    selected: set[tuple[int, int]] = set()
    for i in range(len(features)):
        neighbors = []
        for (a, b), count in scores.items():
            if a == i or b == i:
                other = b if a == i else a
                neighbors.append((-count, other, (a, b)))
        neighbors.sort()
        selected.update(item[2] for item in neighbors[:m])
    return sorted(selected, key=lambda p: (-scores[p], p[0], p[1]))
