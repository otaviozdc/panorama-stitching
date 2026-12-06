"""Parte A: detecção, matching, RANSAC, DLT e grafo de registro."""
from __future__ import annotations

import numpy as np

from src.common.types import Homography, Image, RegistrationResult
from src.registration.features import detect_and_describe
from src.registration.graph import (chain_homographies, choose_reference,
                                    connected_components, match_all)
from src.registration.matching import candidate_pairs

__all__ = ["register"]


def register(images: list[Image], *, detector: str = "harris", n_features: int = 2000,
             ratio: float = 0.8, ransac_iters: int = 500, ransac_eps: float = 3.0,
             alpha: float = 8.0, beta: float = 0.3, seed: int = 0
             ) -> RegistrationResult:
    """Registra imagens e monta um único panorama da maior componente conexa.

    As homografias pareadas são DLT/RANSAC; o maior componente vira o panorama e as
    imagens restantes recebem H=None. O ponto de referência é escolhido pelo grau
    ponderado em inliers, e as demais H são compostas pela árvore de máximo spanning.
    """
    if detector.lower() != "harris":
        raise ValueError("detector suportado no momento: 'harris'")
    if not images:
        raise ValueError("informe ao menos uma imagem")
    if n_features <= 0:
        raise ValueError("n_features deve ser positivo")
    rng = np.random.default_rng(seed)
    features = [detect_and_describe(im, n_features=n_features) for im in images]
    pairs = candidate_pairs(features, m=6)
    matches = match_all(features, pairs, ratio=ratio, ransac_iters=ransac_iters,
                        eps=ransac_eps, alpha=alpha, beta=beta, rng=rng,
                        image_shapes=[im.shape[:2] for im in images])
    accepted = [(i, j) for (i, j), match in matches.items() if match.accepted]
    components = connected_components(len(images), accepted)
    # Prioriza o maior componente; desempate determinístico pelo menor índice inicial.
    panorama_component = min(components, key=lambda c: (-len(c), c[0]))
    ref = choose_reference(panorama_component, matches)
    chained: dict[int, Homography]
    if len(panorama_component) == 1:
        chained = {ref: np.eye(3, dtype=np.float64)}
    else:
        chained = chain_homographies(panorama_component, ref, matches)
    homographies: list[Homography | None] = [None] * len(images)
    for index, H in chained.items():
        homographies[index] = H
    pair_inliers = {key: match.n_inliers for key, match in matches.items()}
    return RegistrationResult(images=list(images), homographies=homographies,
                              ref_index=ref, components=components,
                              pair_inliers=pair_inliers)
