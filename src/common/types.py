"""Tipos e convenções compartilhados (contrato congelado entre Parte A e Parte B).

Convenções:
- Imagens: np.ndarray float32 em [0, 1], shape (H, W, 3), RGB. BGR<->RGB só em common/io.py.
- Pontos: array (N, 2) em (x, y) = (coluna, linha), float64. Homogêneas: (3, N).
- Homografia: H_i mapeia pixels da imagem i para o referencial do panorama
  (p_ref ~ H_i · p_i). float64 (3, 3), normalizada com H[2, 2] = 1. Referência = identidade.
- Pareadas: H_ij mapeia imagem j -> imagem i (p_i ~ H_ij · p_j).
- Origem: o referencial do panorama pode ter coordenadas negativas; o offset do canvas
  é responsabilidade da Parte B.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import json
import numpy as np

Image = np.ndarray        # float32, (H, W, 3), RGB, [0, 1]
Points = np.ndarray       # float64, (N, 2), (x, y)
Homography = np.ndarray   # float64, (3, 3), H[2, 2] == 1
BlendMode = Literal["none", "linear", "multiband"]


@dataclass
class Features:
    keypoints: Points            # (N, 2)
    descriptors: np.ndarray      # (N, D) float32, normalizados
    scales: np.ndarray           # (N,) nível da pirâmide / sigma
    orientations: np.ndarray     # (N,) radianos


@dataclass
class PairMatch:
    i: int
    j: int
    H_ij: Homography             # j -> i
    idx_i: np.ndarray            # (M,) índices em features[i]
    idx_j: np.ndarray            # (M,) índices em features[j]
    inlier_mask: np.ndarray      # (M,) bool
    n_inliers: int
    n_overlap: int               # n_f do paper
    accepted: bool               # n_inliers > alpha + beta * n_overlap


@dataclass
class RegistrationResult:
    images: list[Image]
    homographies: list[Homography | None]   # None = imagem fora do panorama escolhido
    ref_index: int
    components: list[list[int]]              # componentes conexas do grafo
    pair_inliers: dict[tuple[int, int], int] = field(default_factory=dict)
    image_paths: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        """Salva só homografias + metadados (.npz); imagens são relidas de image_paths."""
        H = np.stack([h if h is not None else np.full((3, 3), np.nan)
                      for h in self.homographies])
        meta = {"ref_index": self.ref_index, "components": self.components,
                "pair_inliers": [[i, j, n] for (i, j), n in self.pair_inliers.items()],
                "image_paths": self.image_paths}
        np.savez(path, homographies=H, meta=json.dumps(meta))

    @staticmethod
    def load(path: str | Path) -> "RegistrationResult":
        from .io import load_images
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        Hs = [None if np.isnan(h).any() else h for h in d["homographies"]]
        return RegistrationResult(
            images=load_images(meta["image_paths"]), homographies=Hs,
            ref_index=meta["ref_index"], components=meta["components"],
            pair_inliers={(i, j): n for i, j, n in meta["pair_inliers"]},
            image_paths=meta["image_paths"])


# ---- Funções públicas (assinaturas congeladas) ----
# Parte A: src/registration/__init__.py
# def register(images: list[Image], *, detector: str = "harris", n_features: int = 2000,
#              ratio: float = 0.8, ransac_iters: int = 500, ransac_eps: float = 3.0,
#              alpha: float = 8.0, beta: float = 0.3, seed: int = 0) -> RegistrationResult
#
# Parte B: src/rendering/__init__.py
# def render(result: RegistrationResult, *, blend: BlendMode = "multiband", gain: bool = True,
#            n_bands: int = 5, projection: Literal["planar", "cylindrical"] = "planar",
#            crop: bool = True, max_canvas_px: int = 40_000_000) -> Image
