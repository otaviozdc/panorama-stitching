"""Testes de gain.py: estatísticas de sobreposição, sistema linear e recuperação de ganhos."""
import numpy as np
import pytest

from src.rendering.canvas import compute_canvas, to_canvas
from src.rendering.gain import apply_gains, overlap_stats, solve_gains
from src.rendering.warp import paste_to_canvas, warp_image
from tools.make_synthetic import make_synthetic, make_world

G_TRUE = np.array([0.8, 1.15, 0.9, 1.25])


def warp_set(pieces, Hs):
    Toff, shape = compute_canvas([p.shape for p in pieces], Hs)
    out = [paste_to_canvas(*warp_image(p, H, shape), shape)
           for p, H in zip(pieces, to_canvas(Hs, Toff))]
    return [o[0] for o in out], [o[1] for o in out]


@pytest.fixture(scope="module")
def synth():
    world = make_world(400, 1100, seed=11)
    ds = make_synthetic(world, n=4, seed=11, gains=G_TRUE)
    return warp_set(ds.pieces, ds.H_ref)


def toy():
    """Canvas 4×10: imagem 0 = 0.2 nas colunas 0–5, imagem 1 = 0.6 nas colunas 3–9."""
    a = np.zeros((4, 10, 3), np.float32); ma = np.zeros((4, 10), bool)
    b = np.zeros((4, 10, 3), np.float32); mb = np.zeros((4, 10), bool)
    a[:, :6] = 0.2; ma[:, :6] = True
    b[:, 3:] = 0.6; mb[:, 3:] = True
    return [a, b], [ma, mb]


def weighted_overlap_diff(N, I):
    """Σ N_ij |I_ij − I_ji| / Σ N_ij: diferença média de brilho nas sobreposições."""
    return float((N * np.abs(I - I.T)).sum() / N.sum())


def test_overlap_stats_toy():
    warped, masks = toy()
    N, I = overlap_stats(warped, masks)
    assert N.shape == (2, 2) and I.shape == (2, 2)
    np.testing.assert_array_equal(N, [[0, 12], [12, 0]])      # diagonal ignorada
    np.testing.assert_allclose([I[0, 1], I[1, 0]], [0.2, 0.6], atol=1e-6)


def test_overlap_stats_per_channel():
    warped, masks = toy()
    warped[0][..., 2] = 0.5                                     # azul diferente na imagem 0
    _, I = overlap_stats(warped, masks, per_channel=True)
    assert I.shape == (2, 2, 3)
    np.testing.assert_allclose(I[0, 1], [0.2, 0.2, 0.5], atol=1e-6)


def test_equal_intensities_give_unit_gains():
    # g = 1 zera o termo de dados e o de prior ao mesmo tempo: solução exata
    N = np.array([[0, 100, 0], [100, 0, 50], [0, 50, 0]], float)
    I = np.full((3, 3), 0.4)
    np.testing.assert_allclose(solve_gains(N, I), 1.0, atol=1e-10)


def test_two_images_weak_prior_ratio():
    warped, masks = toy()
    N, I = overlap_stats(warped, masks)
    g = solve_gains(N, I, sigma_g=10.0)
    assert g[0] / g[1] == pytest.approx(3.0, rel=1e-3)          # g0·0.2 = g1·0.6


def test_isolated_image_gets_unit_gain():
    N = np.array([[0, 80, 0], [80, 0, 0], [0, 0, 0]], float)
    I = np.array([[0, 0.3, 0], [0.5, 0, 0], [0, 0, 0]])
    g = solve_gains(N, I)                                       # não pode ser singular
    assert g[2] == pytest.approx(1.0)
    assert g[0] > 1 > g[1]


def test_no_overlap_at_all():
    np.testing.assert_array_equal(solve_gains(np.zeros((3, 3)), np.zeros((3, 3))), 1.0)


def test_recovers_synthetic_gains(synth):
    # Teste do plano: ganhos recuperados com erro < 5% a menos de escala (g_i ∝ 1/g_true_i).
    warped, masks = synth
    for per_channel in (False, True):
        N, I = overlap_stats(warped, masks, per_channel=per_channel)
        g = solve_gains(N, I, sigma_g=10.0)
        r = g * (G_TRUE if g.ndim == 1 else G_TRUE[:, None])
        assert np.abs(r / r.mean() - 1).max() < 0.05


def test_default_prior_reduces_overlap_difference(synth):
    warped, masks = synth
    N, I = overlap_stats(warped, masks)
    g = solve_gains(N, I)                                       # σ_N = 10/255, σ_g = 0.1
    assert np.all((g > 0.5) & (g < 1.5))
    N2, I2 = overlap_stats(apply_gains(warped, g), masks)
    np.testing.assert_array_equal(N2, N)
    assert weighted_overlap_diff(N2, I2) < 0.5 * weighted_overlap_diff(N, I)


def test_apply_gains_shapes_and_clip():
    imgs = [np.full((2, 2, 3), 0.6, np.float32), np.full((2, 2, 3), 0.5, np.float32)]
    out = apply_gains(imgs, np.array([2.0, 0.5]))
    assert out[0].max() == 1.0 and out[1].max() == pytest.approx(0.25)
    out = apply_gains(imgs, np.array([[1, 1, 0.5], [1, 2, 1]]))
    np.testing.assert_allclose(out[0][0, 0], [0.6, 0.6, 0.3])
    np.testing.assert_allclose(out[1][0, 0], [0.5, 1.0, 0.5])
    assert all(o.dtype == np.float32 for o in out)
    assert imgs[0].max() == pytest.approx(0.6)                  # entrada não é alterada
