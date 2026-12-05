"""Testes de render(): pipeline da Parte B ponta a ponta com o conjunto sintético."""
import numpy as np
import pytest

from src.common.types import RegistrationResult
from src.rendering import prepare_canvas, render
from src.rendering.crop import largest_valid_rectangle
from src.rendering.warp import paste_to_canvas, warp_image
from tools.make_synthetic import make_synthetic, make_world

G_TRUE = np.array([0.85, 1.2, 0.9])


@pytest.fixture(scope="module")
def world():
    return make_world(400, 1100, seed=21)


def result_from(ds, extra_noise=False):
    imgs, Hs = list(ds.pieces), list(ds.H_ref)
    if extra_noise:                       # imagem fora do panorama: H = None
        imgs.append(np.zeros((50, 60, 3), np.float32)); Hs.append(None)
    return RegistrationResult(images=imgs, homographies=Hs, ref_index=ds.ref_index,
                              components=[list(range(len(ds.pieces)))])


def ground_truth(world, ds, T, shape):
    gt, _ = paste_to_canvas(*warp_image(world, T @ np.linalg.inv(ds.H_world[ds.ref_index]),
                                        shape), shape)
    return gt


@pytest.mark.parametrize("blend", ["none", "linear", "multiband"])
def test_render_matches_world_without_crop(world, blend):
    ds = make_synthetic(world, n=3, seed=21)
    res = result_from(ds, extra_noise=True)
    out = render(res, blend=blend, gain=False, crop=False)
    T, shape, warped, masks, _ = prepare_canvas(res)
    assert out.shape == shape + (3,) and out.dtype == np.float32
    assert len(warped) == 3                                     # a imagem com H = None saiu
    union = np.logical_or.reduce(masks)
    assert np.abs(out - ground_truth(world, ds, T, shape))[union].mean() < 0.01
    assert np.all(out[~union] == 0)


def test_render_crop_is_subimage_without_holes(world):
    ds = make_synthetic(world, n=3, seed=22)
    res = result_from(ds)
    full = render(res, gain=False, crop=False)
    cropped = render(res, gain=False, crop=True)
    _, _, _, masks, _ = prepare_canvas(res)
    y0, y1, x0, x1 = largest_valid_rectangle(np.logical_or.reduce(masks))
    np.testing.assert_array_equal(cropped, full[y0:y1, x0:x1])
    assert cropped.min() > 0.0                                  # mundo ≥ 0.05: nenhum buraco
    assert cropped.shape[0] > 0.8 * ds.pieces[0].shape[0]


def test_gain_makes_exposure_uniform(world):
    ds = make_synthetic(world, n=3, seed=23, gains=G_TRUE)
    res = result_from(ds)
    T, shape, _, masks, _ = prepare_canvas(res)
    union = np.logical_or.reduce(masks)
    gt = ground_truth(world, ds, T, shape)

    def ratio_spread(out):          # dispersão de out/gt: 0 se a exposição for uniforme
        r = (out[union].mean(1) / gt[union].mean(1))
        return r.std() / r.mean()

    s_off = ratio_spread(render(res, blend="linear", gain=False, crop=False))
    s_on = ratio_spread(render(res, blend="linear", gain=True, crop=False))
    assert s_on < 0.6 * s_off


def test_render_errors(world):
    ds = make_synthetic(world, n=3, seed=24)
    res = result_from(ds)
    with pytest.raises(NotImplementedError, match="Parte A"):
        render(res, projection="cylindrical")
    with pytest.raises(ValueError, match="blend"):
        render(res, blend="poisson")
    with pytest.raises(ValueError, match="max_px"):
        render(res, max_canvas_px=1000)
    empty = RegistrationResult(images=ds.pieces, homographies=[None] * 3, ref_index=0,
                               components=[])
    with pytest.raises(ValueError):
        render(empty)
