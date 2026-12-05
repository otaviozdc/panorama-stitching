"""Testes de crop.py: maior retângulo dentro da máscara, contra força bruta."""
import numpy as np
import pytest

from src.rendering.crop import largest_valid_rectangle


def brute_force_area(mask):
    """Maior área de retângulo todo True por força bruta com soma de prefixos 2D (oráculo)."""
    h, w = mask.shape
    S = np.zeros((h + 1, w + 1), int)
    S[1:, 1:] = mask.astype(int).cumsum(0).cumsum(1)
    best = 0
    for y0 in range(h):
        for y1 in range(y0 + 1, h + 1):
            for x0 in range(w):
                for x1 in range(x0 + 1, w + 1):
                    area = (y1 - y0) * (x1 - x0)
                    if area > best and S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0] == area:
                        best = area
    return best


def check_rect(mask, rect):
    y0, y1, x0, x1 = rect
    assert 0 <= y0 <= y1 <= mask.shape[0] and 0 <= x0 <= x1 <= mask.shape[1]
    assert mask[y0:y1, x0:x1].all()
    return (y1 - y0) * (x1 - x0)


@pytest.mark.parametrize("seed", range(25))
def test_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(1, 9, 2)
    mask = rng.random((h, w)) < rng.uniform(0.4, 0.95)
    assert check_rect(mask, largest_valid_rectangle(mask)) == brute_force_area(mask)


def test_full_and_empty():
    assert largest_valid_rectangle(np.ones((7, 11), bool)) == (0, 7, 0, 11)
    assert largest_valid_rectangle(np.zeros((7, 11), bool)) == (0, 0, 0, 0)


def test_single_pixel_and_line():
    m = np.zeros((5, 5), bool); m[2, 3] = True
    assert largest_valid_rectangle(m) == (2, 3, 3, 4)
    m = np.zeros((5, 9), bool); m[4, 1:8] = True
    assert largest_valid_rectangle(m) == (4, 5, 1, 8)


def test_l_shape_and_staircase():
    m = np.zeros((10, 10), bool)
    m[:, :3] = True                  # 10×3 = 30
    m[7:, :] = True                  # 3×10 = 30, empate de área; qualquer um serve
    assert check_rect(m, largest_valid_rectangle(m)) == 30
    stair = np.tri(12, 18, 4, dtype=bool)[::-1]                 # escada: pior caso p/ a pilha
    assert check_rect(stair, largest_valid_rectangle(stair)) == brute_force_area(stair)


def test_panorama_like_mask_large():
    """Máscara de panorama (quadriláteros inclinados) em tamanho realista, rápido."""
    import time
    h, w = 900, 3000
    yy, xx = np.mgrid[0:h, 0:w]
    m = (yy > 40 + 0.02 * xx) & (yy < h - 30 - 0.01 * xx) & (xx > 10) & (xx < w - 25)
    t = time.time()
    rect = largest_valid_rectangle(m)
    assert time.time() - t < 5.0
    area = check_rect(m, rect)
    assert area > 0.9 * m.sum()                                 # trapézio: ~94% da área
