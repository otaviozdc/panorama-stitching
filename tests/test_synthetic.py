"""Testes de tools/make_synthetic.py e da consistência com warp/canvas (primeiro mini-panorama)."""
import numpy as np
import pytest

from src.common.geometry import apply_h
from src.common.types import RegistrationResult
from src.rendering.canvas import compute_canvas, to_canvas
from src.rendering.warp import paste_to_canvas, warp_image
from tools.make_synthetic import make_synthetic, make_world, save_synthetic


@pytest.fixture(scope="module")
def world():
    return make_world(400, 1100, seed=3)


def test_world_range(world):
    assert world.dtype == np.float32 and world.shape == (400, 1100, 3)
    assert world.min() >= 0.05 - 1e-6 and world.max() <= 0.75 + 1e-6


def test_homographies_consistent(world):
    ds = make_synthetic(world, n=3, seed=1)
    assert ds.ref_index == 1
    np.testing.assert_array_equal(ds.H_ref[1], np.eye(3))
    p = np.random.default_rng(0).uniform(0, 200, (10, 2))
    for i in range(3):
        assert ds.H_ref[i][2, 2] == pytest.approx(1.0)
        # G_ref · H_i == G_i (como transformações projetivas)
        np.testing.assert_allclose(apply_h(ds.H_world[ds.ref_index] @ ds.H_ref[i], p),
                                   apply_h(ds.H_world[i], p), atol=1e-8)


def test_pieces_sample_world(world):
    ds = make_synthetic(world, n=3, seed=2)
    ph, pw = ds.pieces[0].shape[:2]
    # pixel inteiro do pedaço deve bater com o mundo amostrado no ponto G_i·(u, v)
    from src.rendering.warp import bilinear_sample
    for i, piece in enumerate(ds.pieces):
        vs, us = np.mgrid[5:ph - 5:17, 5:pw - 5:17]
        xy = apply_h(ds.H_world[i], np.c_[us.ravel(), vs.ravel()].astype(float))
        vals, m = bilinear_sample(world, xy[:, 0], xy[:, 1])
        assert m.all()
        assert np.abs(vals - piece[vs.ravel(), us.ravel()]).mean() < 5e-3


def test_gains_applied_exactly(world):
    g = np.array([0.8, 1.0, 1.25])
    ds_g = make_synthetic(world, n=3, seed=4, gains=g)
    ds_1 = make_synthetic(world, n=3, seed=4)
    for i in range(3):
        np.testing.assert_allclose(ds_g.pieces[i], ds_1.pieces[i] * g[i], atol=1e-6)


def test_overlaps_agree_after_warp(world):
    """Mini-panorama sem blending: nas sobreposições os pedaços warpados concordam."""
    ds = make_synthetic(world, n=3, seed=5)
    shapes = [p.shape for p in ds.pieces]
    Toff, cshape = compute_canvas(shapes, ds.H_ref)
    Hc = to_canvas(ds.H_ref, Toff)
    canv = [paste_to_canvas(*warp_image(p, H, cshape), cshape) for p, H in zip(ds.pieces, Hc)]
    for i in range(2):
        (a, ma), (b, mb) = canv[i], canv[i + 1]
        ov = ma & mb
        assert ov.sum() > 0.2 * ma.sum()                  # ~35% de sobreposição
        # dupla interpolação (gerar + warpar) => erro pequeno, não zero
        assert np.abs(a[ov] - b[ov]).mean() < 0.02


def test_save_and_load(tmp_path, world):
    ds = make_synthetic(world, n=3, seed=6, gains=True)
    reg_path = save_synthetic(ds, tmp_path / "syn", world)
    reg = RegistrationResult.load(reg_path)
    assert reg.ref_index == 1 and reg.components == [[0, 1, 2]]
    for a, b in zip(reg.homographies, ds.H_ref):
        np.testing.assert_allclose(a, b)
    for a, b in zip(reg.images, ds.pieces):
        assert np.abs(a - b).max() <= 0.5 / 255 + 1e-6
    truth = np.load(tmp_path / "syn" / "truth.npz")
    np.testing.assert_allclose(truth["gains"], ds.gains)
    assert np.all((ds.gains >= 0.7) & (ds.gains <= 1.3))


def test_piece_outside_world_raises():
    with pytest.raises(ValueError, match="sai do mundo"):
        make_synthetic(make_world(100, 200), n=3, piece_shape=(95, 120))
