"""CLI do panorama: registro (Parte A) + renderização (Parte B).

Exemplos:
    python main.py data/set1 --blend multiband --gain
    python main.py --registration data/synthetic/registration.npz --blend linear --no-crop
    python main.py data/set1 --save-registration results/set1_reg.npz

Com --registration, as homografias vêm de um .npz salvo (RegistrationResult.save),
sem rodar a Parte A. É o modo usado enquanto o registro está em desenvolvimento.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.common.io import load_images, save_image
from src.common.types import RegistrationResult
from src.rendering import render

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> list[Path]:
    """Imagens da pasta em ordem alfabética."""
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"nenhuma imagem em {folder}")
    return paths


def run_registration(folder: Path, args: argparse.Namespace) -> RegistrationResult:
    try:
        from src.registration import register
    except ImportError as e:
        raise SystemExit("a Parte A (src/registration) ainda não está disponível; "
                         f"use --registration arquivo.npz ({e})")
    paths = list_images(folder)
    images = load_images(paths)
    res = register(images, seed=args.seed)
    res.image_paths = [str(p) for p in paths]
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", type=Path, help="pasta com as fotos")
    ap.add_argument("--registration", type=Path, help=".npz com um RegistrationResult salvo")
    ap.add_argument("--save-registration", type=Path, help="salva o registro calculado")
    ap.add_argument("--blend", choices=["none", "linear", "multiband"], default="multiband")
    ap.add_argument("--gain", action=argparse.BooleanOptionalAction, default=True,
                    help="gain compensation (padrão: ligado)")
    ap.add_argument("--bands", type=int, default=5, help="níveis do multi-band")
    ap.add_argument("--projection", choices=["planar", "cylindrical"], default="planar")
    ap.add_argument("--crop", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-canvas-mpx", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="arquivo de saída (padrão: results/<nome>.png)")
    args = ap.parse_args(argv)

    if args.registration is None and args.input is None:
        ap.error("informe a pasta de imagens ou --registration arquivo.npz")

    t0 = time.perf_counter()
    if args.registration is not None:
        result = RegistrationResult.load(args.registration)
        name = args.registration.stem
        print(f"registro: carregado de {args.registration} ({time.perf_counter() - t0:.2f}s)")
    else:
        result = run_registration(args.input, args)
        name = args.input.name
        print(f"registro: {sum(h is not None for h in result.homographies)}/"
              f"{len(result.homographies)} imagens no panorama ({time.perf_counter() - t0:.2f}s)")
        if args.save_registration:
            result.save(args.save_registration)

    pano = render(result, blend=args.blend, gain=args.gain, n_bands=args.bands,
                  projection=args.projection, crop=args.crop,
                  max_canvas_px=int(args.max_canvas_mpx * 1e6), log=print)
    out = args.out or Path("results") / f"{name}_{args.blend}.png"
    save_image(out, pano)
    print(f"panorama {pano.shape[1]}×{pano.shape[0]} salvo em {out} "
          f"(total {time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
