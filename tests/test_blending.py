"""Testes de blending.py (Fase 2: feather, none, linear)."""
import numpy as np
import pytest

from src.rendering.blending import (blend_linear, blend_multiband, blend_none, feather_weights,
                                   max_weight_maps)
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


# ---------------------------------------------------------------- Fase 3: multi-band

def two_crops(world, x_split_a, x_start_b, shift_b=0.0):
    """Recortes [0, x_split_a) e [x_start_b, W) do mundo. shift_b desloca o registro de B
    (erro de alinhamento simulado) e o mundo é warpado para o canvas."""
    left, right = world[:, :x_split_a], world[:, x_start_b:]
    Hs = [np.eye(3), T(x_start_b + shift_b, 0)]
    Toff, shape = compute_canvas([left.shape, right.shape], Hs)
    return warp_all([left, right], to_canvas(Hs, Toff), shape)


def test_max_weight_maps_partition():
    rng = np.random.default_rng(3)
    ws = [rng.random((20, 30)).astype(np.float32) for _ in range(3)]
    ws[0][:, :10] = 0; ws[1][:, :5] = 0; ws[2][:, :5] = 0
    ws[1][5:8, 20:25] = ws[2][5:8, 20:25] = 2.0                 # empate: vence o menor índice
    maps = max_weight_maps(ws)
    assert all(m.dtype == np.float32 and set(np.unique(m)) <= {0.0, 1.0} for m in maps)
    total = np.add.reduce(maps)
    np.testing.assert_array_equal(total, (np.maximum.reduce(ws) > 0).astype(np.float32))
    assert np.all(maps[1][5:8, 20:25] == 1) and np.all(maps[2][5:8, 20:25] == 0)
    stack = np.stack(ws)
    np.testing.assert_array_equal(np.argmax(stack, 0)[total > 0],
                                  np.argmax(np.stack(maps), 0)[total > 0])


@pytest.mark.parametrize("n_bands", [1, 3, 5])
def test_multiband_identical_images_no_seam(n_bands):
    # Teste do plano: duas imagens idênticas sobrepostas → resultado igual à imagem.
    world = np.random.default_rng(0).random((50, 120, 3)).astype(np.float32)
    ims, masks, ws = two_crops(world, 70, 45)
    out = blend_multiband(ims, ws, n_bands=n_bands)
    assert out.shape == world.shape and out.dtype == np.float32
    assert np.abs(out - world).max() < 1e-5


def test_multiband_one_band_is_hard_seam():
    rng = np.random.default_rng(1)
    ims = [rng.random((30, 40, 3)).astype(np.float32) for _ in range(2)]
    ws = [feather_weights((30, 40)), np.roll(feather_weights((30, 40)), 15, axis=1)]
    ws[1][:, :15] = 0
    out = blend_multiband(ims, ws, n_bands=1)
    maps = max_weight_maps(ws)
    np.testing.assert_allclose(out, ims[0] * maps[0][..., None] + ims[1] * maps[1][..., None],
                               atol=1e-6)


def test_multiband_constant_no_dark_halo():
    """Máscaras irregulares e partes do canvas descobertas: sem preto vazando para dentro."""
    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w]
    m1 = (xx - 30) ** 2 + (yy - 32) ** 2 < 28 ** 2
    m2 = (xx > 40) & (xx < 90) & (yy > 5) & (yy < 60)
    c = np.full((h, w, 3), 0.5, np.float32)
    ims = [c * m1[..., None], c * m2[..., None]]
    ws = [feather_weights((h, w)) * m1, feather_weights((h, w)) * m2]
    out = blend_multiband(ims, ws, n_bands=5)
    union = m1 | m2
    assert np.abs(out[union] - 0.5).max() < 1e-5
    assert np.all(out[~union] == 0)


def test_multiband_synthetic_matches_world():
    world = make_world(400, 1100, seed=7)
    ds = make_synthetic(world, n=3, seed=7)
    Toff, shape = compute_canvas([p.shape for p in ds.pieces], ds.H_ref)
    ims, masks, ws = warp_all(ds.pieces, to_canvas(ds.H_ref, Toff), shape)
    union = np.logical_or.reduce(masks)
    gt, _ = paste_to_canvas(*warp_image(world, Toff @ np.linalg.inv(ds.H_world[ds.ref_index]),
                                        shape), shape)
    out = blend_multiband(ims, ws, n_bands=5)
    assert np.abs(out - gt)[union].mean() < 0.01
    assert np.all(out[~union] == 0)
    assert out.min() >= 0 and out.max() <= 1


def test_multiband_smooths_exposure_step():
    world = np.full((60, 200, 3), 0.5, np.float32)
    a, b = world[:, :120] * 0.8, world[:, 60:] * 1.2
    Hs = [np.eye(3), T(60, 0)]
    Toff, shape = compute_canvas([a.shape, b.shape], Hs)
    ims, masks, ws = warp_all([a, b], to_canvas(Hs, Toff), shape)
    row_none = blend_none(ims, masks)[30, :, 0]
    row_mb = blend_multiband(ims, ws, n_bands=5)[30, :, 0]
    assert np.abs(np.diff(row_none)).max() > 0.15
    assert np.abs(np.diff(row_mb)).max() < 0.03
    np.testing.assert_allclose(row_mb[:20], 0.4, atol=1e-3)     # longe da emenda: intacto
    np.testing.assert_allclose(row_mb[-20:], 0.6, atol=1e-3)


def test_multiband_keeps_detail_under_misalignment():
    """Com 2 px de erro de registro, o linear faz média de texturas deslocadas (fantasma,
    perde alta frequência); o multi-band pega as altas frequências de uma imagem só."""
    import cv2
    rng = np.random.default_rng(5)
    world = cv2.GaussianBlur(rng.random((80, 240, 3)).astype(np.float32), (0, 0), 0.7)
    ims, masks, ws = two_crops(world, 150, 90, shift_b=2.0)

    def hf_energy(img):                                         # |Laplaciano| na sobreposição
        g = img[10:-10, 105:135].mean(axis=2)
        return np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
                      - g[1:-1, :-2] - g[1:-1, 2:]).mean()

    e_lin = hf_energy(blend_linear(ims, ws))
    e_mb = hf_energy(blend_multiband(ims, ws, n_bands=5))
    e_ref = hf_energy(ims[0])
    assert e_mb > 1.2 * e_lin
    assert e_mb > 0.85 * e_ref


def test_multiband_bad_args():
    im = [np.zeros((8, 8, 3), np.float32)]
    with pytest.raises(ValueError):
        blend_multiband(im, [np.ones((8, 8), np.float32)], n_bands=0)
    with pytest.raises(ValueError):
        blend_multiband(im, [np.ones((8, 9), np.float32)])
