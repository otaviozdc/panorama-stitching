"""Grafo de matches válidos e composição de homografias até uma referência."""
from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np

from src.common.types import Features, Homography, PairMatch
from src.registration.matching import match_ratio
from src.registration.ransac import ransac_homography


def match_all(features: list[Features], pairs: list[tuple[int, int]], **ransac_kw
              ) -> dict[tuple[int, int], PairMatch]:
    """Executa matching + RANSAC nos pares e aplica n_i > alpha + beta*n_overlap."""
    alpha = float(ransac_kw.pop("alpha", 8.0))
    beta = float(ransac_kw.pop("beta", 0.3))
    ratio = float(ransac_kw.pop("ratio", 0.8))
    rng = ransac_kw.pop("rng", None)
    image_shapes = ransac_kw.pop("image_shapes", None)
    if "ransac_iters" in ransac_kw:
        ransac_kw["n_iters"] = ransac_kw.pop("ransac_iters")
    if "ransac_eps" in ransac_kw:
        ransac_kw["eps"] = ransac_kw.pop("ransac_eps")
    result: dict[tuple[int, int], PairMatch] = {}
    for i, j in sorted({(min(int(i), int(j)), max(int(i), int(j))) for i, j in pairs}):
        if i == j or i < 0 or j >= len(features):
            continue
        fi, fj = features[i], features[j]
        idx_i, idx_j = match_ratio(fi.descriptors, fj.descriptors, ratio=ratio,
                                   cross_check=True)
        if len(idx_i) < 4:
            continue
        # H_ij segue o contrato: pontos de j para i.
        src, dst = fj.keypoints[idx_j], fi.keypoints[idx_i]
        try:
            H_ij, inliers = ransac_homography(src, dst, rng=rng, **ransac_kw)
        except ValueError:
            continue
        if image_shapes is not None:
            h, w = image_shapes[i][:2]
        else:
            # A estrutura Features do contrato não contém o shape. Para chamadas diretas
            # sem image_shapes, usamos a extensão observada dos keypoints como aproximação;
            # register() sempre passa as dimensões exatas.
            xy_i = fi.keypoints
            w = max(1, int(np.ceil(xy_i[:, 0].max() + 1))) if len(xy_i) else 1
            h = max(1, int(np.ceil(xy_i[:, 1].max() + 1))) if len(xy_i) else 1
        n_overlap = count_overlap_features(H_ij, fj.keypoints, (h, w))
        n_inliers = int(inliers.sum())
        accepted = n_inliers > alpha + beta * n_overlap
        result[(i, j)] = PairMatch(i, j, H_ij, idx_i, idx_j, inliers,
                                   n_inliers, n_overlap, accepted)
    return result


def count_overlap_features(H_ij: Homography, kp_j: np.ndarray,
                           shape_i: tuple[int, int]) -> int:
    """Número de pontos de j que H_ij projeta para dentro da imagem i (n_f)."""
    points = np.asarray(kp_j, dtype=np.float64)
    if points.size == 0:
        return 0
    h, w = int(shape_i[0]), int(shape_i[1])
    ph = np.asarray(H_ij, dtype=np.float64) @ np.vstack((points.T, np.ones(len(points))))
    denom = ph[2]
    valid = np.isfinite(ph).all(axis=0) & (denom > 1e-12)
    x = np.full(len(points), np.nan); y = np.full(len(points), np.nan)
    x[valid] = ph[0, valid] / denom[valid]
    y[valid] = ph[1, valid] / denom[valid]
    return int((valid & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)).sum())


def connected_components(n: int, edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Componentes conexas com union-find; inclui imagens sem arestas como singletons."""
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    for a, b in edges:
        if not 0 <= a < n or not 0 <= b < n:
            raise ValueError(f"aresta fora do grafo: {(a, b)}")
        union(a, b)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def choose_reference(component: list[int], matches: dict[tuple[int, int], PairMatch]) -> int:
    """Escolhe o nó de maior grau ponderado por inliers, com desempate pelo menor índice."""
    if not component:
        raise ValueError("component vazio")
    members = set(component)
    score = {i: 0 for i in component}
    for (i, j), match in matches.items():
        if match.accepted and i in members and j in members:
            score[i] += match.n_inliers
            score[j] += match.n_inliers
    return min(component, key=lambda i: (-score[i], i))


def _normalize(H: np.ndarray) -> Homography:
    H = np.asarray(H, dtype=np.float64)
    if abs(H[2, 2]) > 1e-12:
        return H / H[2, 2]
    norm = np.linalg.norm(H)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("homografia inválida durante encadeamento")
    return H / norm


def chain_homographies(component: list[int], ref: int,
                       matches: dict[tuple[int, int], PairMatch]) -> dict[int, Homography]:
    """MST de peso máximo e BFS para compor H_ref<-i a partir da referência."""
    if ref not in component:
        raise ValueError("referência deve pertencer ao componente")
    members = set(component)
    edges = sorted((m.n_inliers, i, j, m) for (i, j), m in matches.items()
                   if m.accepted and i in members and j in members)
    edges.reverse()
    parent = {i: i for i in component}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree: dict[int, list[tuple[int, Homography]]] = {i: [] for i in component}
    for _, i, j, match in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        parent[rj] = ri
        # Stored H_ij maps j -> i.
        tree[i].append((j, np.asarray(match.H_ij, dtype=np.float64)))
        try:
            tree[j].append((i, np.linalg.inv(match.H_ij)))
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"homografia singular no par {(i, j)}") from exc

    homographies: dict[int, Homography] = {ref: np.eye(3, dtype=np.float64)}
    queue = deque([ref])
    while queue:
        current = queue.popleft()
        for child, H_current_child in tree[current]:
            if child in homographies:
                continue
            homographies[child] = _normalize(homographies[current] @ H_current_child)
            queue.append(child)
    if len(homographies) != len(component):
        missing = sorted(members - homographies.keys())
        raise ValueError(f"árvore de matches não conecta o componente; faltam {missing}")
    return homographies
