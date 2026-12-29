"""Analytic limits of the Hwang-Freed functions (PLAN.md WP1 items 1 to 3)."""
import numpy as np
import pytest
from scipy.integrate import quad

from md2nmrdp.hwang_freed import box_factor, correlation, spectral_density, trusted_time_s


def test_correlation_limits():
    assert np.isclose(correlation(0.0), 1, rtol=2e-5)
    u = 1e4
    assert np.isclose(correlation(u) * 6 * np.sqrt(np.pi) * u**1.5, 1, rtol=1e-3)
    # reference values of check_model.log (Slurm job 282395)
    assert np.allclose(correlation([1.0, 10.0]), [0.08011336, 0.00292743], rtol=1e-6)


def test_spectral_density_limits():
    assert spectral_density(0.0) == pytest.approx(4 / 9, rel=1e-15)
    w = 1e-8
    assert (spectral_density(0) - spectral_density(w)) / np.sqrt(w) == pytest.approx(np.sqrt(2) / 6, rel=1e-3)


@pytest.mark.parametrize("w", [0.01, 0.3, 3.0, 30.0])
def test_spectral_density_closed_form_equals_integral(w):
    """P eq. 21: (54/pi) int dx / [p(x) (1 + w^2/x^4)]."""
    f = lambda x: x**4 / ((81 + 9 * x**2 - 2 * x**4 + x**6) * (x**4 + w**2))
    integral = 54 / np.pi * quad(f, 0, np.inf, epsabs=0, epsrel=1e-12, limit=500)[0]
    assert spectral_density(w) == pytest.approx(integral, rel=1e-8)


@pytest.mark.parametrize("lam", [2.0, 4.0, 10.0])
def test_start_radius_at_zero(lam):
    assert correlation(0.0, start_radius=lam) == pytest.approx(1 - lam**-3, abs=3e-5)


def test_start_radius_large_equals_infinite_system():
    u = [0.1, 1.0, 10.0]
    assert np.allclose(correlation(u, start_radius=1000.0), correlation(u), rtol=1e-5)


# Finite-volume solution of the l = 2 radial diffusion equation with a reflecting wall at d and start
# distances r0 < R (check_model.py, function pde, n = 6000 cells, implicit Euler; check_model.log of
# Slurm job 282395, 4_phosphor_alkyl_il/docs/notes/2026-12-21_hf_check/).
U_PDE = [0.01, 0.1, 1.0, 5.0, 20.0, 50.0]
G_PDE = {
    2.0: [8.038343e-01, 4.617411e-01, 2.925015e-02, 7.790706e-04, 2.608712e-05, 2.678320e-06],
    4.0: [9.132098e-01, 5.703321e-01, 6.541681e-02, 2.900533e-03, 1.126426e-04, 1.193914e-05],
    10.0: [9.278348e-01, 5.849572e-01, 7.914497e-02, 7.185183e-03, 5.196954e-04, 6.663808e-05],
}


@pytest.mark.parametrize("lam", G_PDE)
def test_start_radius_against_diffusion_equation(lam):
    assert np.allclose(correlation(U_PDE, start_radius=lam), G_PDE[lam], rtol=2e-3, atol=0)


def test_box_factor():
    """P eqs. 26, 27 by adaptive quadrature. check_model.log prints 1.2556: its midpoint grid starts half a
    cell below x_P, which overestimates the cut integral at this u by 0.25 %."""
    lam, theta = 10.0, 2.53
    u, x_p = lam**2 / (4 * np.pi), theta / lam
    f = lambda x, u: x**2 * np.exp(-u * x**2) / (81 + 9 * x**2 - 2 * x**4 + x**6)
    cut = lambda u, a: quad(f, a, np.inf, args=(u,), epsabs=0, epsrel=1e-12, limit=500)[0]
    s = cut(u, 0) / cut(0, 0) / (cut(u, x_p) / cut(0, x_p))
    assert box_factor(u, lam, theta) == pytest.approx(s, rel=1e-5)
    assert s == pytest.approx(1.2587, abs=1e-4)
    assert box_factor(0.0, lam) == pytest.approx(1, rel=1e-12)


def test_trusted_time():
    """Tony 2026 Table S1, 323 K: L = 8.1040 nm, D' = 2 x 3.70e-11 m^2/s, t_tr = 17.66 ns."""
    assert trusted_time_s(8.1040e-9, 2 * 3.70e-11) == pytest.approx(17.66e-9, abs=0.005e-9)
