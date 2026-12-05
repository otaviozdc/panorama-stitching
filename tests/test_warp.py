"""Testes de warp.py: bilinear, warp inverso, máscara, faixas e comparação com o oráculo OpenCV."""
import cv2
import numpy as np
import pytest

from src.rendering.canvas import compute_canvas, to_canvas
from src.rendering.warp import bilinear_sample, paste_to_canvas, warp_image


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return rng.random((37, 53, 3)).astype(np.float32)   # tamanhos ímpares de propósito


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])


def test_bilinear_integer_points_exact(img):
    ys, xs = np.mgrid[0:37, 0:53].astype(np.float64)
    vals, mask = bilinear_sample(img, xs, ys)
    assert mask.all()
    np.testing.assert_array_equal(vals, img)            # inclui última linha/coluna


def test_bilinear_midpoints_are_averages(img):
    vals, mask = bilinear_sample(img, np.array([2.5]), np.array([4.5]))
    expected = img[4:6, 2:4].mean(axis=(0, 1))
    np.testing.assert_allclose(vals[0], expected, atol=1e-6)
    # reta: ao longo de x com y inteiro, interpolação linear
    vals, _ = bilinear_sample(img, np.array([10.25]), np.array([7.0]))
    np.testing.assert_allclose(vals[0], 0.75 * img[7, 10] + 0.25 * img[7, 11], atol=1e-6)


def test_bilinear_mask_bounds(img):
    x = np.array([-0.01, 0.0, 52.0, 52.01, np.nan, 10.0])
    y = np.array([5.0, 5.0, 36.0, 5.0, 5.0, -3.0])
    vals, mask = bilinear_sample(img, x, y)
    assert mask.tolist() == [False, True, True, False, False, False]
    assert np.all(vals[~mask] == 0)


def test_bilinear_grayscale():
    g = np.arange(12, dtype=np.float32).reshape(3, 4)
    vals, mask = bilinear_sample(g, np.array([1.5]), np.array([0.5]))
    assert vals.shape == (1,) and mask.all()
    np.testing.assert_allclose(vals, [(1 + 2 + 5 + 6) / 4])


def test_warp_identity(img):
    warped, mask, bbox = warp_image(img, np.eye(3), img.shape[:2])
    assert bbox == (0, 37, 0, 53)
    assert mask.all()
    assert np.abs(warped - img).max() < 1e-6


def test_warp_integer_translation_equals_roll(img):
    # Teste do plano: translação (5, 3) == np.roll na região válida.
    canvas_shape = img.shape[:2]
    warped, mask, bbox = warp_image(img, T(5, 3), canvas_shape)
    full, full_mask = paste_to_canvas(warped, mask, bbox, canvas_shape)
    rolled = np.roll(img, shift=(3, 5), axis=(0, 1))
    assert full_mask[3:, 5:].all() and not full_mask[:3].any() and not full_mask[:, :5].any()
    assert np.abs(full[3:, 5:] - rolled[3:, 5:]).max() < 1e-6


def test_warp_fractional_translation(img):
    canvas_shape = (40, 60)
    warped, mask, bbox = warp_image(img, T(2.5, 1.0), canvas_shape)
    full, fm = paste_to_canvas(warped, mask, bbox, canvas_shape)
    # canvas (v, u) vem de (u − 2.5, v − 1): média de colunas vizinhas
    expected = 0.5 * (img[:, 0:-1] + img[:, 1:])          # x = 0.5 .. 51.5
    np.testing.assert_allclose(full[1:38, 3:55], expected, atol=1e-6)
    assert fm[1:38, 3:55].all() and not fm[:, :3].any() and not fm[:, 55:].any()


def test_warp_matches_opencv_oracle(img):
    big = cv2.resize(img, (200, 150), interpolation=cv2.INTER_LINEAR)
    H = np.array([[0.95, -0.08, 0], [0.06, 1.02, 0], [4e-4, -2e-4, 1.0]])
    Toff, shape = compute_canvas([big.shape], [H])
    (Hc,) = to_canvas([H], Toff)
    warped, mask, bbox = warp_image(big, Hc, shape)
    full, fm = paste_to_canvas(warped, mask, bbox, shape)
    ref = cv2.warpPerspective(big, Hc, (shape[1], shape[0]), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
    ref_valid = np.all(ref >= 0, axis=2)
    # interior das duas máscaras (erode 1 px para ignorar diferenças de arredondamento na borda)
    inner = cv2.erode(fm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ref_valid
    assert inner.sum() > 0.8 * fm.sum()
    # OpenCV usa pesos bilineares em ponto fixo (1/32 px), daí a tolerância de ~1e-2
    assert np.abs(full[inner] - ref[inner]).max() < 2e-2
    assert np.abs(full[inner] - ref[inner]).mean() < 2e-3
    # máscaras concordam a menos da borda
    assert (fm ^ ref_valid).sum() < 0.02 * fm.sum()


def test_warp_chunked_equals_full(img):
    H = np.array([[1.1, 0.1, 3], [-0.05, 0.9, 2], [1e-3, 5e-4, 1.0]])
    Toff, shape = compute_canvas([img.shape], [H])
    (Hc,) = to_canvas([H], Toff)
    a = warp_image(img, Hc, shape)
    b = warp_image(img, Hc, shape, max_chunk_px=7)        # força faixas de 1 linha
    assert a[2] == b[2]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_warp_bbox_clipped_to_canvas(img):
    warped, mask, bbox = warp_image(img, T(-10, 30), (50, 50))
    assert bbox == (30, 50, 0, 43)
    assert warped.shape == (20, 43, 3) and mask.all()
    np.testing.assert_array_equal(warped, img[:20, 10:])


def test_warp_inverse_roundtrip(img):
    # warp com H e depois com H⁻¹ devolve a imagem (a menos da suavização bilinear: usa H afim
    # de escala 2, cuja ida amostra exatamente pixels intercalados)
    H = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 1]])
    up, m_up, bb = warp_image(img, H, (73, 105))
    assert bb == (0, 73, 0, 105) and m_up.all()
    down, m_down, _ = warp_image(up, np.linalg.inv(H), img.shape[:2])
    assert m_down.all()
    assert np.abs(down - img).max() < 1e-6
