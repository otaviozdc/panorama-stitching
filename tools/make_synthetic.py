"""Gera um conjunto sintético de panorama com homografias verdadeiras conhecidas.

Ideia: uma imagem grande ("mundo") é a cena. Cada pedaço i é definido por uma homografia
G_i: pedaço → mundo (translação ao longo de x + rotação leve + escala leve + perspectiva leve),
e o pedaço é renderizado por warping inverso: pedaço(u, v) = mundo(G_i · (u, v, 1)).
As homografias verdadeiras no contrato (pedaço i → referencial do panorama = pedaço ref) são
    H_i = G_ref⁻¹ · G_i,     com H_ref = I.
Opcionalmente cada pedaço é multiplicado por um ganho g_i ∈ [0.7, 1.3] (teste de gain).

Fica em tools/: pode usar funções de alto nível do OpenCV (aqui, o warp de perspectiva do
OpenCV gera os pedaços — um gerador independente do warp de src/, útil como oráculo).

Uso:
    python tools/make_synthetic.py --out data/synthetic --n 4 --gains
    python tools/make_synthetic.py --image foto_grande.jpg --out data/synthetic_foto
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.geometry import apply_h  # noqa: E402
from src.common.io import load_image, save_image  # noqa: E402
from src.common.types import Homography, Image, RegistrationResult  # noqa: E402


@dataclass
class SyntheticSet:
    pieces: list[Image]              # pedaços (com ganho aplicado, se houver)
    H_world: list[Homography]        # g_i: pedaço i -> mundo
    H_ref: list[Homography]          # h_i: pedaço i -> pedaço ref (contrato)
    ref_index: int
    gains: np.ndarray                # shape (n,) ganho aplicado em cada pedaço


def make_world(height: int = 900, width: int = 2600, seed: int = 0) -> Image:
    """Cena procedural rica em textura e cantos, com intensidades em [0.05, 0.75].

    O teto de 0.75 deixa espaço para ganhos até 1.3 sem saturar (0.75·1.3 < 1), de modo
    que o ganho aplicado continua exatamente recuperável.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), np.float32)
    # textura multiescala: ruído borrado em várias escalas
    for sigma, amp in [(40, 0.5), (12, 0.3), (3, 0.2)]:
        noise = rng.standard_normal((height, width, 3)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
        noise /= np.abs(noise).max() + 1e-8
        img += amp * noise
    # formas com bordas e cantos nítidos
    for _ in range(int(height * width / 6000)):
        color = tuple(float(c) for c in rng.uniform(-1, 1, 3))
        cx, cy = int(rng.integers(0, width)), int(rng.integers(0, height))
        kind = rng.integers(0, 3)
        if kind == 0:
            w2, h2 = rng.integers(8, 60, 2)
            cv2.rectangle(img, (cx - int(w2), cy - int(h2)), (cx + int(w2), cy + int(h2)), color, -1)
        elif kind == 1:
            cv2.circle(img, (cx, cy), int(rng.integers(5, 40)), color, -1)
        else:
            dx, dy = rng.integers(-80, 80, 2)
            cv2.line(img, (cx, cy), (cx + int(dx), cy + int(dy)), color, int(rng.integers(2, 6)))
    img -= img.min()
    img /= img.max() + 1e-8
    return (0.05 + 0.70 * img).astype(np.float32)


def _piece_homography(rng: np.random.Generator, piece_shape: tuple[int, int],
                      center: tuple[float, float], max_rot_deg: float,
                      max_scale: float, max_persp: float) -> Homography:
    """G = T(centro no mundo) · R(θ)·S(s) · P(p) · T(−centro do pedaço).

    P = [[1,0,0],[0,1,0],[p1,p2,1]] com |p|·meia-largura ≲ max_persp (variação relativa de w).
    """
    ph, pw = piece_shape
    c_piece = np.array([[1, 0, -(pw - 1) / 2], [0, 1, -(ph - 1) / 2], [0, 0, 1]], float)
    th = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    s = 1.0 + rng.uniform(-max_scale, max_scale)
    rs = np.array([[s * np.cos(th), -s * np.sin(th), 0], [s * np.sin(th), s * np.cos(th), 0],
                   [0, 0, 1]])
    p = rng.uniform(-max_persp, max_persp, 2) / (np.array([pw, ph]) / 2)
    persp = np.array([[1, 0, 0], [0, 1, 0], [p[0], p[1], 1]])
    t_world = np.array([[1, 0, center[0]], [0, 1, center[1]], [0, 0, 1]], float)
    G = t_world @ rs @ persp @ c_piece
    return G / G[2, 2]


def make_synthetic(world: Image, n: int = 4, piece_shape: tuple[int, int] | None = None,
                   overlap: float = 0.35, gains: bool | np.ndarray = False, seed: int = 0,
                   max_rot_deg: float = 3.0, max_scale: float = 0.05,
                   max_persp: float = 0.03, ref_index: int | None = None) -> SyntheticSet:
    """Recorta n pedaços sobrepostos (lado a lado em x) do mundo com H conhecidas.

    piece_shape=None escolhe um tamanho que ocupa ~80% da largura do mundo.
    gains=True sorteia g_i ∈ [0.7, 1.3]; um array define os ganhos explicitamente.
    Levanta ValueError se algum pedaço sair do mundo (aumente o mundo ou reduza as perturbações).
    """
    rng = np.random.default_rng(seed)
    wh, ww = world.shape[:2]
    step_frac = 1.0 - overlap
    if piece_shape is None:
        pw = int(0.8 * ww / (1 + (n - 1) * step_frac))
        ph = int(min(0.65 * wh, 0.75 * pw))
        piece_shape = (ph, pw)
    ph, pw = piece_shape
    step = pw * step_frac
    span = pw + (n - 1) * step
    x_start = (ww - span) / 2 + (pw - 1) / 2
    ref = n // 2 if ref_index is None else ref_index

    G: list[Homography] = []
    for i in range(n):
        center = (x_start + i * step, (wh - 1) / 2 + rng.uniform(-0.05, 0.05) * ph)
        Gi = _piece_homography(rng, piece_shape, center, max_rot_deg, max_scale, max_persp)
        corners = apply_h(Gi, np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], float))
        if (corners.min() < 1) or (corners[:, 0].max() > ww - 2) or (corners[:, 1].max() > wh - 2):
            raise ValueError(f"pedaço {i} sai do mundo {wh}×{ww}; use um mundo maior")
        G.append(Gi)

    if isinstance(gains, np.ndarray):
        g = gains.astype(np.float64)
    elif gains:
        g = rng.uniform(0.7, 1.3, n)
    else:
        g = np.ones(n)

    pieces: list[Image] = []
    for i in range(n):
        # com WARP_INVERSE_MAP a matriz é destino -> fonte: pedaço(u,v) = mundo(G_i·(u,v))
        piece = cv2.warpPerspective(world, G[i], (pw, ph),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REFLECT)
        pieces.append(np.clip(piece * g[i], 0.0, 1.0).astype(np.float32))

    G_ref_inv = np.linalg.inv(G[ref])
    H_ref = []
    for i in range(n):
        Hi = G_ref_inv @ G[i]
        H_ref.append(Hi / Hi[2, 2])
    H_ref[ref] = np.eye(3)
    return SyntheticSet(pieces, G, H_ref, ref, g)


def save_synthetic(ds: SyntheticSet, out_dir: str | Path, world: Image | None = None) -> Path:
    """Salva piece_XX.png, registration.npz (RegistrationResult) e truth.npz (G_i, ganhos)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, p in enumerate(ds.pieces):
        path = out / f"piece_{i:02d}.png"
        save_image(path, p)
        paths.append(str(path))
    if world is not None:
        save_image(out / "world.png", world)
    n = len(ds.pieces)
    reg = RegistrationResult(images=ds.pieces, homographies=ds.H_ref, ref_index=ds.ref_index,
                             components=[list(range(n))], image_paths=paths)
    reg_path = out / "registration.npz"
    reg.save(reg_path)
    np.savez(out / "truth.npz", H_world=np.stack(ds.H_world), H_ref=np.stack(ds.H_ref),
             gains=ds.gains, ref_index=ds.ref_index)
    return reg_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--image", help="foto grande usada como mundo (padrão: cena procedural)")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--overlap", type=float, default=0.35)
    ap.add_argument("--gains", action="store_true", help="aplica ganhos aleatórios em [0.7, 1.3]")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.image:
        # comprime para [0.05, 0.75] para que ganhos até 1.3 não saturem
        world = 0.05 + 0.70 * load_image(args.image)
    else:
        world = make_world(seed=args.seed)
    ds = make_synthetic(world, n=args.n, overlap=args.overlap, gains=args.gains, seed=args.seed)
    reg_path = save_synthetic(ds, args.out, world)
    print(f"{len(ds.pieces)} pedaços {ds.pieces[0].shape[:2]} em {args.out}; ref = {ds.ref_index}; "
          f"ganhos = {np.round(ds.gains, 3).tolist()}; registro: {reg_path}")


if __name__ == "__main__":
    main()
