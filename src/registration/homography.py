"""Homografia por DLT normalizado de Hartley, resolvido com SVD do NumPy."""
from __future__ import annotations

import numpy as np

from src.common.types import Homography, Points


def normalize_points(p: Points) -> tuple[Points, np.ndarray]:
    """Centra pontos e os escala para distância média √2; retorna pontos e T."""
    points = np.asarray(p, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("p deve ter shape (N,2), N > 0")
    if not np.isfinite(points).all():
        raise ValueError("p contém coordenadas não finitas")
    center = points.mean(axis=0)
    centered = points - center
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if mean_distance <= np.finfo(np.float64).eps:
        raise ValueError("pontos degenerados: distância média nula")
    scale = np.sqrt(2.0) / mean_distance
    T = np.array([[scale, 0.0, -scale * center[0]],
                  [0.0, scale, -scale * center[1]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    normalized = centered * scale
    return normalized, T


def _normalize_h(H: np.ndarray) -> Homography:
    H = np.asarray(H, dtype=np.float64)
    if not np.isfinite(H).all():
        raise ValueError("homografia não finita")
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        norm = np.linalg.norm(H)
        if norm <= 1e-15:
            raise ValueError("homografia nula")
        H = H / norm
        # O contrato prefere H[2,2] = 1 sempre que possível. Uma homografia cujo H22=0
        # não pode ser representada nessa normalização, então mantemos a forma unitária.
    return H


def dlt(src: Points, dst: Points) -> Homography:
    """Estima H tal que dst ~ H·src, com Hartley normalization e SVD."""
    source = np.asarray(src, dtype=np.float64)
    target = np.asarray(dst, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape != target.shape:
        raise ValueError("src e dst devem ter o mesmo shape (N,2)")
    if len(source) < 4:
        raise ValueError("DLT precisa de pelo menos quatro correspondências")
    sn, Ts = normalize_points(source)
    dn, Td = normalize_points(target)
    x, y = sn[:, 0], sn[:, 1]
    xp, yp = dn[:, 0], dn[:, 1]
    A = np.zeros((2 * len(source), 9), dtype=np.float64)
    A[0::2] = np.column_stack((-x, -y, -np.ones(len(x)), np.zeros(len(x)),
                               np.zeros(len(x)), np.zeros(len(x)), x * xp, y * xp, xp))
    A[1::2] = np.column_stack((np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x)),
                               -x, -y, -np.ones(len(x)), x * yp, y * yp, yp))
    try:
        _, singular, Vt = np.linalg.svd(A, full_matrices=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("SVD falhou ao estimar homografia") from exc
    # Para 4 pares, A é 8×9 e full_matrices=True é necessário para obter o vetor nulo.
    rank8_value = singular[-1] if A.shape[0] == 8 else singular[-2]
    if len(singular) < 8 or singular[0] <= 0 or rank8_value / singular[0] < 1e-12:
        # Para mais de quatro pares, singular[-1] é o valor nulo esperado da solução;
        # a condição relevante é o oitavo valor singular (posto mínimo 8).
        raise ValueError("correspondências degeneradas para DLT")
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return _normalize_h(H)


def _project(H: Homography, points: Points) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    ph = np.asarray(H, dtype=np.float64) @ np.vstack((p.T, np.ones(len(p))))
    w = ph[2]
    out = np.full((len(p), 2), np.inf, dtype=np.float64)
    valid = np.isfinite(ph).all(axis=0) & (np.abs(w) > 1e-12)
    out[valid] = (ph[:2, valid] / w[valid]).T
    return out


def reprojection_error(H: Homography, src: Points, dst: Points) -> np.ndarray:
    """Erro de transferência direta em pixels para cada correspondência."""
    source, target = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("src e dst devem ter o mesmo shape (N,2)")
    projected = _project(H, source)
    error = np.linalg.norm(projected - target, axis=1)
    error[~np.isfinite(error)] = np.inf
    return error


def symmetric_transfer_error(H: Homography, src: Points, dst: Points) -> np.ndarray:
    """Erro simétrico de transferência: média quadrática dos dois sentidos."""
    forward = reprojection_error(H, src, dst)
    try:
        backward = reprojection_error(np.linalg.inv(H), dst, src)
    except np.linalg.LinAlgError:
        return np.full(len(forward), np.inf)
    return np.sqrt((forward * forward + backward * backward) / 2.0)
