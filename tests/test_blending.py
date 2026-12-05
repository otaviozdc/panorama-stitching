"""Testes de blending.py (Fase 2: feather, none, linear)."""
import numpy as np
import pytest

from src.rendering.blending import blend_linear, blend_none, feather_weights
from src.rendering.canvas import compute_canvas, to_canvas
from src.rendering.warp import paste_to_canvas, warp_image
from tools.make_synthetic import make_synthetic, make_world


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])


def warp_all(images, Hs, shape):
    """Warpa imagens e pesos de feathering para o canvas inteiro."""
    out_i, out_m, out_w = [], [], []
    for im, H in zip(images, Hs):
        wi, mi = paste_to_canvas(*warp_image(im, H, shape), shape)
        ww, _ = paste_to_canvas(*warp_image(feather_weights(im.shape), H, shape), shape)
        out_i.append(wi)
        out_m.append(mi)
        out_w.append(ww * mi)
    return out_i, out_m, out_w


@pytest.mark.parametrize("shape", [(5, 7), (6, 8), (1, 3)])
def test_feather_weights(shape):
    w = feather_weights(shape)
    assert w.shape == shape and w.dtype == np.float32
    assert w.min() > 0 and w.max() <= 1
    np.testing.assert_allclose(w, w[::-1, ::-1])            # simétrico
    h, ww = shape
    if h % 2 and ww % 2:
        assert w[h // 2, ww // 2] == pytest.approx(1.0)
    # perfil 1D linear e decrescente do centro para a borda
    row = w[h // 2]
    assert np.all(np.diff(row[: (ww + 1) // 2]) >= -1e-7)


def test_feather_border_value():
    w = feather_weights((9, 10))
    assert w[4, 0] == pytest.approx(1 / 10)                 # 1/W na coluna de borda


def test_blend_none_last_on_top():
    a = np.full((4, 6, 3), 0.2, np.float32)
    b = np.full((4, 6, 3), 0.8, np.float32)
    ma = np.zeros((4, 6), bool); ma[:, :4] = True
    mb = np.zeros((4, 6), bool); mb[:, 2:5] = True
    out = blend_none([a, b], [ma, mb])
    np.testing.assert_allclose(out[0], [[.2] * 3, [.2] * 3, [.8] * 3, [.8] * 3, [.8] * 3, [0] * 3])


def test_blend_linear_weighted_average_and_holes():
    a = np.full((2, 3, 3), 0.2, np.float32)
    b = np.full((2, 3, 3), 0.8, np.float32)
    wa = np.array([[1, 1, 0], [3, 0, 0]], np.float32)
    wb = np.array([[0, 1, 0], [1, 1, 0]], np.float32)
    out = blend_linear([a, b], [wa, wb])
    np.testing.assert_allclose(out[..., 0], [[.2, .5, 0], [.35, .8, 0]], atol=1e-6)


def test_identical_images_no_seam():
    # Teste do plano: duas imagens idênticas sobrepostas → resultado igual à imagem.
    rng = np.random.default_rng(0)
    world = rng.random((50, 120, 3)).astype(np.float32)
    left, right = world[:, :70], world[:, 45:]
    Toff, shape = compute_canvas([left.shape, right.shape], [np.eye(3), T(45, 0)])
    assert shape == (50, 120)
    ims, masks, ws = warp_all([left, right], to_canvas([np.eye(3), T(45, 0)], Toff), shape)
    for out in (blend_linear(ims, ws), blend_none(ims, masks)):
        assert np.abs(out - world).max() < 1e-6


def test_linear_blend_synthetic_matches_world():
    """Pedaços com H não triviais: o blend linear reproduz o mundo e não cria buracos."""
    world = make_world(400, 1100, seed=7)
    ds = make_synthetic(world, n=3, seed=7)
    Toff, shape = compute_canvas([p.shape for p in ds.pieces], ds.H_ref)
    Hc = to_canvas(ds.H_ref, Toff)
    ims, masks, ws = warp_all(ds.pieces, Hc, shape)
    union = np.logical_or.reduce(masks)
    gt, gt_m = paste_to_canvas(*warp_image(world, Toff @ np.linalg.inv(ds.H_world[ds.ref_index]),
                                           shape), shape)
    assert gt_m[union].all()
    for out in (blend_linear(ims, ws), blend_none(ims, masks)):
        err = np.abs(out - gt)[union]
        assert err.mean() < 0.01
        assert np.all(out[~union] == 0)
    # sem buracos: todo pixel coberto tem peso > 0
    assert np.all(np.add.reduce(ws)[union] > 0)


def test_linear_reduces_exposure_step():
    """Com ganhos diferentes, o linear suaviza o degrau de brilho que o none deixa."""
    world = np.full((60, 160, 3), 0.5, np.float32)
    a, b = world[:, :100] * 0.8, world[:, 60:] * 1.2
    Hs = [np.eye(3), T(60, 0)]
    Toff, shape = compute_canvas([a.shape, b.shape], Hs)
    ims, masks, ws = warp_all([a, b], to_canvas(Hs, Toff), shape)
    row_none = blend_none(ims, masks)[30, :, 0]
    row_lin = blend_linear(ims, ws)[30, :, 0]
    assert np.abs(np.diff(row_none)).max() > 0.15           # degrau de 0.4 → 0.6
    assert np.abs(np.diff(row_lin)).max() < 0.02            # transição gradual


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        blend_linear([np.zeros((3, 3, 3), np.float32)], [np.zeros((3, 4), np.float32)])
