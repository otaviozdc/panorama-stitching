"""Detecção Harris multi-escala e descritores MOPS, sem detectores de alto nível.

As imagens do contrato são RGB float32 em [0, 1]. Pontos retornados estão em (x, y)
na imagem original; descritores são patches 8×8 normalizados (média zero, desvio um).
"""
from __future__ import annotations

import cv2
import numpy as np

from src.common.types import Features, Image, Points

_EPS = 1e-8
_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 8.0
_SOBEL_Y = _SOBEL_X.T.copy()


def _gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 2:
        return a
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError("imagem deve ser (H,W), RGB ou ter pelo menos 3 canais")
    # contrato interno RGB (não BGR)
    return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.float32)


def build_pyramid(gray: np.ndarray, n_levels: int = 4, scale: float = 2.0,
                  sigma: float = 1.0) -> list[np.ndarray]:
    """Pirâmide Gaussiana por blur e subamostragem; níveis com fator `scale`."""
    if n_levels < 1 or scale <= 1:
        raise ValueError("n_levels deve ser ≥ 1 e scale deve ser > 1")
    current = np.ascontiguousarray(gray, dtype=np.float32)
    if current.ndim != 2:
        raise ValueError("build_pyramid espera uma imagem em tons de cinza")
    levels = [current]
    for _ in range(1, n_levels):
        blurred = cv2.GaussianBlur(current, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                   borderType=cv2.BORDER_REFLECT)
        if scale == 2.0:
            current = blurred[::2, ::2]
        else:
            h, w = current.shape
            current = cv2.resize(blurred, (max(1, round(w / scale)), max(1, round(h / scale))),
                                 interpolation=cv2.INTER_AREA)
        levels.append(np.ascontiguousarray(current, dtype=np.float32))
    return levels


def harris_response(gray: np.ndarray, sigma_d: float = 1.0,
                    sigma_i: float = 1.5) -> np.ndarray:
    """Resposta Harris MOPS: det(M)/trace(M), com derivadas e tensor suavizados."""
    g = np.ascontiguousarray(gray, dtype=np.float32)
    if g.ndim != 2:
        raise ValueError("harris_response espera uma imagem em tons de cinza")
    if sigma_d > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma_d, sigmaY=sigma_d,
                             borderType=cv2.BORDER_REFLECT)
    ix = cv2.filter2D(g, cv2.CV_32F, _SOBEL_X, borderType=cv2.BORDER_REFLECT)
    iy = cv2.filter2D(g, cv2.CV_32F, _SOBEL_Y, borderType=cv2.BORDER_REFLECT)
    a = cv2.GaussianBlur(ix * ix, (0, 0), sigmaX=sigma_i, sigmaY=sigma_i,
                         borderType=cv2.BORDER_REFLECT)
    b = cv2.GaussianBlur(ix * iy, (0, 0), sigmaX=sigma_i, sigmaY=sigma_i,
                         borderType=cv2.BORDER_REFLECT)
    c = cv2.GaussianBlur(iy * iy, (0, 0), sigmaX=sigma_i, sigmaY=sigma_i,
                         borderType=cv2.BORDER_REFLECT)
    trace = a + c
    response = (a * c - b * b) / (trace + _EPS)
    response[~np.isfinite(response)] = 0.0
    return response


def anms(xy: Points, strength: np.ndarray, n: int,
         c_robust: float = 0.9) -> np.ndarray:
    """Adaptive non-maximal suppression; devolve índices ordenados por raio decrescente."""
    points = np.asarray(xy, dtype=np.float64)
    scores = np.asarray(strength, dtype=np.float64).reshape(-1)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != len(scores):
        raise ValueError("xy deve ter shape (N,2) e strength shape (N,)")
    if n <= 0 or len(points) == 0:
        return np.empty(0, dtype=np.intp)
    if not 0 < c_robust < 1:
        raise ValueError("c_robust deve estar entre 0 e 1")
    finite = np.isfinite(scores) & np.isfinite(points).all(axis=1)
    original = np.flatnonzero(finite)
    if len(original) == 0:
        return np.empty(0, dtype=np.intp)
    order = original[np.argsort(-scores[original], kind="stable")]
    radii = np.full(len(order), np.inf, dtype=np.float64)
    for pos in range(1, len(order)):
        idx = order[pos]
        stronger = order[:pos]
        # brown et al. robust criterion. Earlier equal-strength points break ties
        # deterministically so a flat response plateau cannot give every point ∞ radius
        threshold = scores[idx] / c_robust
        good = scores[stronger] > threshold
        if not good.any():
            # equal Harris plateaus need a stable winner; near-but-not-robustly-
            # stronger responses retain the infinite radius specified by ANMS
            good = scores[stronger] == scores[idx]
        if good.any():
            delta = points[stronger[good]] - points[idx]
            radii[pos] = np.sqrt(np.min(np.einsum("ij,ij->i", delta, delta)))
    rank = np.argsort(-radii, kind="stable")[:min(n, len(order))]
    return order[rank].astype(np.intp, copy=False)


def _sample_bilinear(gray: np.ndarray, x: np.ndarray,
                     y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Amostragem bilinear 2D usada no descritor."""
    h, w = gray.shape
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = (np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= w - 1)
             & (y >= 0) & (y <= h - 1))
    xc = np.clip(np.where(valid, x, 0), 0, w - 1)
    yc = np.clip(np.where(valid, y, 0), 0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.intp), max(w - 2, 0))
    y0 = np.minimum(np.floor(yc).astype(np.intp), max(h - 2, 0))
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = xc - x0, yc - y0
    out = ((1 - fy) * ((1 - fx) * gray[y0, x0] + fx * gray[y0, x1])
           + fy * ((1 - fx) * gray[y1, x0] + fx * gray[y1, x1]))
    out[~valid] = 0
    return out.astype(np.float32), valid


def dominant_orientation(gray: np.ndarray, xy: Points,
                         sigma_o: float = 4.5) -> np.ndarray:
    """Ângulo do gradiente suavizado nos pontos, em radianos."""
    g = np.asarray(gray, dtype=np.float32)
    smooth = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma_o, sigmaY=sigma_o,
                              borderType=cv2.BORDER_REFLECT)
    ix = cv2.filter2D(smooth, cv2.CV_32F, _SOBEL_X, borderType=cv2.BORDER_REFLECT)
    iy = cv2.filter2D(smooth, cv2.CV_32F, _SOBEL_Y, borderType=cv2.BORDER_REFLECT)
    p = np.asarray(xy, dtype=np.float64)
    gx, _ = _sample_bilinear(ix, p[:, 0], p[:, 1])
    gy, _ = _sample_bilinear(iy, p[:, 0], p[:, 1])
    return np.arctan2(gy, gx).astype(np.float32)


def mops_descriptor(gray: np.ndarray, xy: Points,
                    theta: np.ndarray) -> np.ndarray:
    """Amostra patches 40×40 rotacionados e reduz para descritores MOPS 8×8."""
    g = np.asarray(gray, dtype=np.float32)
    p = np.asarray(xy, dtype=np.float64)
    angles = np.asarray(theta, dtype=np.float64).reshape(-1)
    if p.shape != (len(angles), 2):
        raise ValueError("xy e theta devem ter o mesmo número de pontos")
    blurred = cv2.GaussianBlur(g, (0, 0), sigmaX=0.8, sigmaY=0.8,
                               borderType=cv2.BORDER_REFLECT)
    axis = np.arange(8, dtype=np.float64) * 5.0 - 17.5
    gx, gy = np.meshgrid(axis, axis)
    desc = np.empty((len(p), 64), dtype=np.float32)
    for i, ((cx, cy), angle) in enumerate(zip(p, angles)):
        co, si = np.cos(angle), np.sin(angle)
        sx = cx + co * gx - si * gy
        sy = cy + si * gx + co * gy
        patch, valid = _sample_bilinear(blurred, sx, sy)
        if not valid.all():
            desc[i] = np.nan
            continue
        vec = patch.reshape(-1)
        vec = (vec - vec.mean()) / (vec.std() + _EPS)
        desc[i] = vec
    return desc


def detect_and_describe(img: Image, n_features: int = 2000) -> Features:
    """Detecta Harris multi-escala, suprime redundância e calcula MOPS."""
    if n_features <= 0:
        raise ValueError("n_features deve ser positivo")
    gray = _gray(img)
    pyramid = build_pyramid(gray, n_levels=4, scale=2.0, sigma=1.0)
    coords: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    per_level_cap = max(500, min(1500, n_features))
    for level, image in enumerate(pyramid):
        if min(image.shape) < 48:
            continue
        response = harris_response(image)
        local_max = cv2.dilate(response, np.ones((3, 3), np.uint8),
                                borderType=cv2.BORDER_CONSTANT,
                                borderValue=float(response.min()))
        threshold = max(float(response.max()) * 1e-4, 1e-10)
        yy, xx = np.where((response >= local_max) & (response > threshold))
        if len(xx) == 0:
            continue
        strength = response[yy, xx]
        # limita candidatos antes do ANMS para controlar seu custo quadrático
        if len(xx) > per_level_cap:
            keep = np.argpartition(strength, -per_level_cap)[-per_level_cap:]
            xx, yy, strength = xx[keep], yy[keep], strength[keep]
        factor = 2.0 ** level
        coords.append(np.column_stack((xx, yy)).astype(np.float64) * factor)
        scores.append(strength.astype(np.float64))
        scales.append(np.full(len(xx), factor, dtype=np.float32))

    if not coords:
        return Features(np.empty((0, 2), np.float64), np.empty((0, 64), np.float32),
                        np.empty(0, np.float32), np.empty(0, np.float32))
    all_xy = np.concatenate(coords)
    all_scores = np.concatenate(scores)
    all_scales = np.concatenate(scales)
    chosen = anms(all_xy, all_scores, min(max(n_features * 2, n_features), len(all_xy)))
    all_xy, all_scales = all_xy[chosen], all_scales[chosen]

    out_xy: list[np.ndarray] = []
    out_scales: list[float] = []
    out_angles: list[float] = []
    out_desc: list[np.ndarray] = []
    out_rank: list[int] = []
    # compute orientations and descriptors in the source pyramid level so the patch
    # support has the same physical scale as the detected feature
    for factor in np.unique(all_scales):
        ids = np.flatnonzero(all_scales == factor)
        level = int(round(np.log2(float(factor))))
        image = pyramid[level]
        xy_level = all_xy[ids] / factor
        theta = dominant_orientation(image, xy_level)
        descriptors = mops_descriptor(image, xy_level, theta)
        valid = np.isfinite(descriptors).all(axis=1)
        if valid.any():
            out_xy.extend(all_xy[ids[valid]])
            out_scales.extend([float(factor)] * int(valid.sum()))
            out_angles.extend(theta[valid].tolist())
            out_desc.extend(descriptors[valid])
            out_rank.extend(ids[valid].tolist())
    if not out_desc:
        return Features(np.empty((0, 2), np.float64), np.empty((0, 64), np.float32),
                        np.empty(0, np.float32), np.empty(0, np.float32))
    xy = np.asarray(out_xy, dtype=np.float64)
    desc = np.asarray(out_desc, dtype=np.float32)
    order = np.argsort(out_rank, kind="stable")
    xy, desc = xy[order], desc[order]
    out_scales = np.asarray(out_scales, dtype=np.float32)[order].tolist()
    out_angles = np.asarray(out_angles, dtype=np.float32)[order].tolist()
    # shape `chosen` was already ranked by ANMS radius; preserve that order after dropping
    # descriptors whose patches crossed the image boundary
    if len(xy) > n_features:
        xy, desc = xy[:n_features], desc[:n_features]
        out_scales = out_scales[:n_features]
        out_angles = out_angles[:n_features]
    return Features(xy, desc, np.asarray(out_scales, np.float32),
                    np.asarray(out_angles, np.float32))
