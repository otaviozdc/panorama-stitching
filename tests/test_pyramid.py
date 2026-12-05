"""Testes de pyramid.py: reconstrução exata, shapes ímpares, bordas e oráculo OpenCV."""
import cv2
import numpy as np
import pytest

from src.rendering.pyramid import (collapse, gaussian_kernel_5, gaussian_pyramid,
                                   laplacian_pyramid, max_levels, pyr_down, pyr_up)


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return cv2.GaussianBlur(rng.random((61, 87, 3)).astype(np.float32), (0, 0), 1.0)


def test_kernel_sums_to_one():
    k = gaussian_kernel_5()
    assert k.shape == (5,) and k.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(k * 16, [1, 4, 6, 4, 1])


@pytest.mark.parametrize("shape", [(64, 64, 3), (61, 87, 3), (33, 1, 3), (5, 7), (1, 1, 3)])
def test_collapse_reconstructs(shape):
    # Teste do plano: collapse(laplacian_pyramid(img)) com erro < 1e-5, inclusive ímpar.
    x = np.random.default_rng(1).random(shape).astype(np.float32)
    lap = laplacian_pyramid(x, max(1, min(5, max_levels(shape, 1))))
    assert np.abs(collapse(lap) - x).max() < 1e-5


def test_pyramid_shapes_odd(img):
    g = gaussian_pyramid(img, 4)
    assert [p.shape[:2] for p in g] == [(61, 87), (31, 44), (16, 22), (8, 11)]
    lap = laplacian_pyramid(img, 4)
    assert [p.shape for p in lap] == [p.shape for p in g]
    assert all(p.dtype == np.float32 for p in lap)


@pytest.mark.parametrize("shape", [(20, 30), (21, 31), (21, 30, 3)])
def test_constant_preserved_including_border(shape):
    c = np.full(shape, 0.37, np.float32)
    d = pyr_down(c)
    np.testing.assert_allclose(d, 0.37, atol=1e-6)
    np.testing.assert_allclose(pyr_up(d, shape[:2]), 0.37, atol=1e-6)
    lap = laplacian_pyramid(c, 3)
    for band in lap[:-1]:
        assert np.abs(band).max() < 1e-6          # sem detalhe numa imagem constante


def test_pyr_up_linear_ramp_border():
    # rampa linear: a borda não pode ganhar nem perder brilho grosseiramente
    x = np.tile(np.linspace(0, 1, 41, dtype=np.float32), (30, 1))
    up = pyr_up(pyr_down(x), x.shape)
    # a reflexão dobra a rampa na borda do pyr_down; o efeito alcança ~3 px no nível 0
    assert np.abs(up - x)[:, 4:-4].max() < 1e-5   # interior: rampa reproduzida
    assert np.abs(up - x).max() < 0.03            # borda: erro pequeno, sem halo


def test_matches_opencv_in_interior(img):
    # cv2 só no teste, como oráculo (sua borda padrão é REFLECT_101, então compara o interior)
    d = pyr_down(img)
    ref_d = cv2.pyrDown(img)
    assert d.shape == ref_d.shape
    np.testing.assert_allclose(d[2:-2, 2:-2], ref_d[2:-2, 2:-2], atol=1e-5)
    up = pyr_up(d, img.shape[:2])
    ref_up = cv2.pyrUp(d, dstsize=(img.shape[1], img.shape[0]))
    np.testing.assert_allclose(up[3:-3, 3:-3], ref_up[3:-3, 3:-3], atol=1e-5)


def test_pyr_up_rejects_wrong_shape(img):
    with pytest.raises(ValueError):
        pyr_up(pyr_down(img), (img.shape[0] + 2, img.shape[1]))


def test_max_levels():
    assert max_levels((64, 100), 4) == 5          # 64, 32, 16, 8, 4
    assert max_levels((3, 3), 4) == 1


def test_gaussian_pyramid_works_on_weight_maps():
    w = np.zeros((40, 40), np.float32)
    w[:, :20] = 1
    g = gaussian_pyramid(w, 4)
    assert all(p.ndim == 2 for p in g)
    assert all(p.min() >= -1e-6 and p.max() <= 1 + 1e-6 for p in g)
    assert g[3].shape == (5, 5)
    assert g[3][2, 0] > 0.9 and g[3][2, -1] < 0.1      # metade esquerda continua ~1, direita ~0
