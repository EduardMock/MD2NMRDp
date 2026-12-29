"""Cosine transform, KWW functions and R1 formulas against closed forms (PLAN.md WP1 items 4 to 6)."""
import numpy as np
import pytest
from scipy.integrate import quad

import md2nmrdp.spectral as spectral
from md2nmrdp.constants import GAMMA_RAD_S_T, HBAR, MU0
from md2nmrdp.hwang_freed import correlation, spectral_density
from md2nmrdp.spectral import (cosine_transform, kww, kww_correlation_time_s, kww_spectral_density,
                               relaxation_rate)

TAU_S = 1e-9


def lorentzian(omega_rad_s, tau_s=TAU_S):
    return tau_s / (1 + (omega_rad_s * tau_s) ** 2)


def test_cosine_transform_of_exponential():
    t = np.concatenate([[0.0], np.geomspace(1e-6 * TAU_S, 60 * TAU_S, 20000)])
    omega = np.geomspace(1e-3, 1e3, 61) / TAU_S
    assert np.allclose(cosine_transform(t, np.exp(-t / TAU_S), omega), lorentzian(omega), rtol=1e-4, atol=0)
    with pytest.raises(ValueError):
        cosine_transform(t[1:], np.exp(-t[1:] / TAU_S), omega)


def test_cosine_transform_of_hwang_freed_correlation():
    u = np.concatenate([[0.0], np.geomspace(1e-4, 1e4, 800)])
    w = np.array([0.0, 0.01, 0.1, 1.0, 10.0])
    j = cosine_transform(u, correlation(u), w)
    j[0] += 2 / (6 * np.sqrt(np.pi) * np.sqrt(u[-1]))          # tail u^-1.5 / (6 sqrt(pi)) beyond the grid
    assert np.allclose(j, spectral_density(w), rtol=1e-3, atol=0)


def test_kww_beta_one_is_lorentzian():
    omega = np.geomspace(1e-3, 1e2, 26) / TAU_S
    assert np.allclose(kww_spectral_density(omega, 0.7, TAU_S, 1.0), 0.7 * lorentzian(omega), rtol=1e-4, atol=0)


def test_kww_correlation_time():
    """Tony 2026 Tables S2, S3, 323 K: tau_G,KWW = 7.3 ps (short) and 22.4 ps (long)."""
    a, tau, beta = 0.159, 20.2e-12, 0.469
    integral = tau * quad(lambda x: kww(x, a, 1.0, beta), 0, np.inf, epsabs=0, epsrel=1e-10, limit=200)[0]
    assert kww_correlation_time_s(a, tau, beta) == pytest.approx(integral, rel=1e-8)
    assert kww_correlation_time_s(a, tau, beta) == pytest.approx(7.3e-12, abs=0.05e-12)
    assert kww_correlation_time_s(0.219, 62.0e-12, 0.562) == pytest.approx(22.4e-12, abs=0.05e-12)
    assert kww_spectral_density(0.0, a, tau, beta) == pytest.approx(kww_correlation_time_s(a, tau, beta), rel=1e-4)


@pytest.mark.parametrize("omega_tau", [0.1, 1.0, 10.0, 100.0, 1000.0])
def test_kww_stretched_against_quadrature(omega_tau):
    """Quadrature in units of tau (QAWF for the oscillating integral)."""
    ref = TAU_S * quad(lambda x: kww(x, 1.0, 1.0, 0.5), 0, np.inf, weight="cos", wvar=omega_tau)[0]
    assert kww_spectral_density(omega_tau / TAU_S, 1.0, TAU_S, 0.5) == pytest.approx(ref, rel=1e-4)


def test_relaxation_rate_extreme_narrowing():
    sum_r6_m6, tau_s = 2e58, 1e-12
    J = lambda omega: np.full(np.shape(omega), sum_r6_m6 * tau_s)
    c = (MU0 / (4 * np.pi)) ** 2 * HBAR**2 * sum_r6_m6 * tau_s
    g_h, g_f = GAMMA_RAD_S_T["H"], GAMMA_RAD_S_T["F"]
    assert relaxation_rate(J, "H", "H", 1.0) == pytest.approx(1.5 * g_h**4 * c, rel=1e-12)
    assert relaxation_rate(J, "H", "F", 1.0) == pytest.approx(g_h**2 * g_f**2 * c, rel=1e-12)


# 0.1: md2nmrdp/nmrd.py, DDrelax.__init__ (constants) and DDrelax.calc_R1 (R1), with dt_si = 1 (J^n in s)
# and dist = G(0) in m^-6. 0.1 evaluates J^n on a frequency axis in Hz.
MU0_V01, HBAR_V01 = 1.25663706212e-06, 1.0545718176461565e-34
GAMMA_HZ_T_V01 = {"H": 42.577e6, "F": 40.053e6, "P": 17.253e6}


def r1_v01(nuc1, nuc2, b_field, dist, jn_hz):
    constants = (MU0_V01 * HBAR_V01 / (4 * np.pi)) ** 2
    pre_factor = (2 * np.pi) ** 4 * constants * GAMMA_HZ_T_V01[nuc1] ** 2 * GAMMA_HZ_T_V01[nuc2] ** 2 * 0.75 * dist
    w1, w2 = GAMMA_HZ_T_V01[nuc1] * b_field, GAMMA_HZ_T_V01[nuc2] * b_field
    if nuc1 == nuc2:
        return 2 / 5 * pre_factor * (jn_hz(w1) + 4 * jn_hz(w2 * 2))
    return 2 / 15 * pre_factor * (jn_hz(np.abs(w1 - w2)) + 3 * jn_hz(w1) + 6 * jn_hz(w1 + w2))


@pytest.mark.parametrize("pair", ["HH", "FF", "HF", "FH", "PH"])
def test_relaxation_rate_reproduces_0p1(pair, monkeypatch):
    monkeypatch.setattr(spectral, "GAMMA_RAD_S_T", {k: 2 * np.pi * v for k, v in GAMMA_HZ_T_V01.items()})
    monkeypatch.setattr(spectral, "MU0", MU0_V01)
    monkeypatch.setattr(spectral, "HBAR", HBAR_V01)
    g0_m6, field_T = 3e57, np.array([0.01, 0.5, 2.0, 9.4])
    jn_hz = lambda nu_hz: lorentzian(2 * np.pi * nu_hz)
    new = relaxation_rate(lambda omega: g0_m6 * lorentzian(omega), pair[0], pair[1], field_T)
    assert np.allclose(new, r1_v01(pair[0], pair[1], field_T, g0_m6, jn_hz), rtol=1e-12, atol=0)
