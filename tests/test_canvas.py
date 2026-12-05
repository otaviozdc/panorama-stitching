"""Testes de canvas.py: cantos, bounding box, offset e falhas claras."""
import numpy as np
import pytest

from src.common.geometry import apply_h
from src.rendering.canvas import compute_canvas, image_corners, to_canvas


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])


def test_image_corners():
    c = image_corners((4, 6, 3))
    np.testing.assert_array_equal(c, [[0, 0], [5, 0], [5, 3], [0, 3]])


def test_identity_canvas_is_image():
    Toff, shape = compute_canvas([(480, 640)], [np.eye(3)])
    assert shape == (480, 640)
    np.testing.assert_array_equal(Toff, np.eye(3))


def test_negative_coordinates_offset():
    # imagem 1 começa em x = -100.5, y = -20 no referencial do panorama
    shapes = [(100, 200), (100, 200)]
    Hs = [np.eye(3), T(-100.5, -20)]
    Toff, (h, w) = compute_canvas(shapes, Hs)
    np.testing.assert_array_equal(Toff, T(101, 20))          # offset inteiro: floor(-100.5) = -101
    assert (h, w) == (99 + 20 + 1, 199 + 101 + 1)
    Hc = to_canvas(Hs, Toff)
    for s, H in zip(shapes, Hc):
        pts = apply_h(H, image_corners(s))
        assert pts.min() >= 0
        assert pts[:, 0].max() <= w - 1 and pts[:, 1].max() <= h - 1


def test_to_canvas_normalizes_and_keeps_none():
    H = np.array([[2.0, 0, 4], [0, 2, 6], [0, 0, 2]])
    out = to_canvas([H, None], T(3, 1))
    assert out[1] is None
    assert out[0][2, 2] == 1.0
    np.testing.assert_allclose(out[0], T(3, 1) @ H / 2)


def test_none_homographies_ignored():
    _, shape = compute_canvas([(10, 10), (5000, 5000)], [np.eye(3), None])
    assert shape == (10, 10)


def test_max_px_raises():
    with pytest.raises(ValueError, match="max_px"):
        compute_canvas([(1000, 1000)], [np.diag([100.0, 100.0, 1.0])], max_px=1_000_000)


def test_point_behind_camera_raises():
    # w = 1 - 0.01 x  =>  w < 0 para x > 100
    H = np.array([[1, 0, 0], [0, 1, 0], [-0.01, 0, 1.0]])
    with pytest.raises(ValueError, match="w"):
        compute_canvas([(50, 200)], [H])
