"""RANSAC para homografias, com amostras DLT e refinamento pelos inliers."""
from __future__ import annotations

import math

import numpy as np

from src.common.types import Homography, Points
from src.registration.homography import dlt, reprojection_error


def _nondegenerate(points: np.ndarray) -> bool:
    """Rejeita amostras sem extensão 2D suficiente (pontos repetidos/colineares)."""
    p = np.asarray(points, dtype=np.float64)
    if len(np.unique(p, axis=0)) < 4:
        return False
    centered = p - p.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return len(singular) == 2 and singular[0] > 1e-10 and singular[1] / singular[0] > 1e-3


def _required_trials(confidence: float, inlier_fraction: float, cap: int) -> int:
    if inlier_fraction <= 0:
        return cap
    if inlier_fraction >= 1:
        return 1
    good_sample = inlier_fraction ** 4
    if good_sample >= 1:
        return 1
    denom = math.log1p(-good_sample)
    if denom == 0:
        return cap
    return min(cap, max(1, int(math.ceil(math.log1p(-confidence) / denom))))


def ransac_homography(src: Points, dst: Points, n_iters: int = 500,
                      eps: float = 3.0, confidence: float = 0.999,
                      rng: np.random.Generator | None = None
                      ) -> tuple[Homography, np.ndarray]:
    """Estima H : src→dst; retorna H refinada e máscara booleana dos inliers.

    Levanta ValueError se não houver amostras/correspondências suficientes ou se nenhuma
    homografia válida for encontrada. O erro RANSAC é transferência direta em pixels.
    """
    source = np.asarray(src, dtype=np.float64)
    target = np.asarray(dst, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape != target.shape \
            or source.shape[1] != 2:
        raise ValueError("src e dst devem ter o mesmo shape (N,2)")
    if len(source) < 4:
        raise ValueError("RANSAC precisa de pelo menos quatro correspondências")
    if n_iters < 1 or eps <= 0 or not 0 < confidence < 1:
        raise ValueError("n_iters, eps ou confidence inválido")
    original_count = len(source)
    finite = np.isfinite(source).all(axis=1) & np.isfinite(target).all(axis=1)
    valid_indices = np.flatnonzero(finite)
    if not finite.all():
        source, target = source[finite], target[finite]
    if len(source) < 4:
        raise ValueError("menos de quatro correspondências finitas")
    random = rng if rng is not None else np.random.default_rng()
    best_h: Homography | None = None
    best_mask = np.zeros(len(source), dtype=bool)
    best_count, best_error = 0, np.inf
    limit = n_iters
    iteration = 0
    while iteration < limit:
        iteration += 1
        sample = random.choice(len(source), size=4, replace=False)
        if not _nondegenerate(source[sample]) or not _nondegenerate(target[sample]):
            continue
        try:
            H = dlt(source[sample], target[sample])
            errors = reprojection_error(H, source, target)
        except (ValueError, np.linalg.LinAlgError):
            continue
        inliers = errors < eps
        count = int(inliers.sum())
        total_error = float(np.square(errors[inliers]).sum()) if count else np.inf
        if count > best_count or (count == best_count and total_error < best_error):
            best_h, best_mask = H, inliers
            best_count, best_error = count, total_error
            limit = min(limit, _required_trials(confidence, count / len(source), n_iters))
    if best_h is None or best_count < 4:
        raise ValueError("RANSAC não encontrou uma homografia válida")

    # Reestimar com todos os inliers, depois recalcular a máscara e refinar uma vez mais.
    for _ in range(2):
        try:
            refined = dlt(source[best_mask], target[best_mask])
        except (ValueError, np.linalg.LinAlgError):
            break
        errors = reprojection_error(refined, source, target)
        updated = errors < eps
        if int(updated.sum()) < 4:
            break
        best_h, best_mask = refined, updated
    if len(valid_indices) != original_count:
        full_mask = np.zeros(original_count, dtype=bool)
        full_mask[valid_indices] = best_mask
        best_mask = full_mask
    return best_h, best_mask
