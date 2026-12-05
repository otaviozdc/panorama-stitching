"""Testes do código compartilhado: geometria, I/O e serialização do RegistrationResult."""
import cv2
import numpy as np

from src.common.geometry import apply_h, from_homogeneous, to_homogeneous
from src.common.io import load_image, load_images, save_image
from src.common.types import RegistrationResult


def test_homogeneous_roundtrip():
    p = np.random.default_rng(0).uniform(-100, 100, (20, 2))
    ph = to_homogeneous(p)
    assert ph.shape == (3, 20) and np.all(ph[2] == 1)
    np.testing.assert_allclose(from_homogeneous(ph * 3.7), p, atol=1e-12)


def test_apply_h_translation_and_inverse():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 500, (30, 2))
    T = np.array([[1, 0, 5.0], [0, 1, -3.0], [0, 0, 1]])
    np.testing.assert_allclose(apply_h(T, p), p + [5, -3], atol=1e-12)
    H = np.array([[1.1, 0.05, 20], [-0.03, 0.95, 7], [1e-4, -2e-4, 1]])
    np.testing.assert_allclose(apply_h(np.linalg.inv(H), apply_h(H, p)), p, atol=1e-9)


def test_io_roundtrip_and_rgb_order(tmp_path):
    img = np.zeros((4, 5, 3), np.float32)
    img[..., 0] = 1.0                       # vermelho puro em RGB
    img[1, 2] = [0.2, 0.4, 0.6]
    path = tmp_path / "x.png"
    save_image(path, img)
    raw = cv2.imread(str(path))             # BGR uint8
    assert raw[0, 0].tolist() == [0, 0, 255]
    back = load_image(path)
    assert back.dtype == np.float32 and back.shape == (4, 5, 3)
    np.testing.assert_allclose(back, img, atol=0.5 / 255 + 1e-7)


def test_load_gray_becomes_rgb(tmp_path):
    path = tmp_path / "g.png"
    cv2.imwrite(str(path), np.full((3, 3), 128, np.uint8))
    (img,) = load_images([path])
    assert img.shape == (3, 3, 3)
    np.testing.assert_allclose(img, 128 / 255, atol=1e-6)


def test_registration_result_save_load(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"im{i}.png"
        save_image(p, np.full((6, 8, 3), 0.1 * i, np.float32))
        paths.append(str(p))
    H1 = np.array([[1, 0, 5.0], [0, 1, 2.0], [0, 0, 1]])
    res = RegistrationResult(images=load_images(paths), homographies=[np.eye(3), H1, None],
                             ref_index=0, components=[[0, 1], [2]],
                             pair_inliers={(0, 1): 42}, image_paths=paths)
    res.save(tmp_path / "r.npz")
    back = RegistrationResult.load(tmp_path / "r.npz")
    assert back.homographies[2] is None
    np.testing.assert_allclose(back.homographies[1], H1)
    assert back.ref_index == 0 and back.components == [[0, 1], [2]]
    assert back.pair_inliers == {(0, 1): 42}
    assert len(back.images) == 3 and back.images[0].shape == (6, 8, 3)
