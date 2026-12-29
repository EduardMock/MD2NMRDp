"""Spectral densities and dipolar relaxation rates.

Convention: J(omega) = int_0^inf G(t) cos(omega t) dt, one-sided, omega in rad s^-1. With G in m^-6
(G(t) = <sum_j r_ij^-3(0) r_ij^-3(t) P2(cos theta_ij(t))>), J is in m^-6 s; the factor 2/5 (like spins) or
2/15 (unlike spins) is kept in the prefactor of relaxation_rate, not in J (specs/hwang-freed-correction.md).
Equation numbers: P = Paschek et al., J. Chem. Phys. 160, 074102 (2024), arXiv numbering; M = Mock,
master thesis, University of Rostock (2022).
"""
import numpy as np
from scipy.special import gamma

from .constants import GAMMA_RAD_S_T, HBAR, MU0, SPIN


def cosine_transform(t_s, g, omega_rad_s):
    """Integrate g(t) cos(omega t) from 0 to the last time, exactly for g linear between the points.

    Per segment [t_k, t_k+1] with mean time m_k, width h_k and step dg_k (integration by parts):
    g_N t_N sinc(omega t_N) - sum_k dg_k m_k sinc(omega m_k) sinc(omega h_k / 2), sinc(x) = sin(x)/x.
    At omega = 0 this is the trapezoid rule. Any grid, e.g. log-spaced; nothing is added beyond t_N. Where
    g curves, the steps must stay below 1/omega; beyond that the error grows steeply (exp(-t/tau) on a log
    grid of 2500 points per decade: 2e-6 up to omega tau = 1e3; of 550 per decade: 2 % at omega tau = 1e3).

    Parameters
    ----------
    t_s : array_like
        Times in s, increasing, starting at 0.
    g : array_like
        Function values at *t_s*, any unit.
    omega_rad_s : array_like
        Angular frequencies in rad s^-1.

    Returns
    -------
    ndarray
        The integral in (unit of g) s, shape of *omega_rad_s*.

    Raises
    ------
    ValueError
        *t_s* does not start at 0.
    """
    t, g = np.asarray(t_s, float), np.asarray(g, float)
    if t[0] != 0:
        raise ValueError(f"the time grid must start at t = 0, not at {t[0]} s")
    w = np.asarray(omega_rad_s, float)[..., None] / np.pi        # np.sinc(x) = sin(pi x) / (pi x)
    m, h, dg = (t[1:] + t[:-1]) / 2, np.diff(t), np.diff(g)
    return g[-1] * t[-1] * np.sinc(w[..., 0] * t[-1]) - (dg * m * np.sinc(w * m) * np.sinc(w * h / 2)).sum(-1)


def kww(t_s, amplitude, tau_s, beta):
    """Return the Kohlrausch-Williams-Watts function A exp(-(t/tau)^beta) (P eq. 35)."""
    return amplitude * np.exp(-(np.asarray(t_s, float) / tau_s) ** beta)


def kww_correlation_time_s(amplitude, tau_s, beta):
    """Return the integral of the KWW function, A tau Gamma(1/beta) / beta, in s (P eq. 38)."""
    return amplitude * tau_s * gamma(1 / beta) / beta


def kww_spectral_density(omega_rad_s, amplitude, tau_s, beta):
    """Compute the cosine transform of the KWW function numerically (no closed form, P eqs. 42, 43).

    Log-spaced grid of 1000 points per decade, from 1e-4 of the shorter of tau and 1/omega_max to the time
    where (t/tau)^beta = 50. Relative error below 1e-4 up to omega tau = 100 (beta = 1 is the worst case;
    0.8 % at omega tau = 1e3).

    Parameters
    ----------
    omega_rad_s : array_like
        Angular frequencies in rad s^-1.
    amplitude, tau_s, beta : float
        KWW parameters; tau in s.

    Returns
    -------
    ndarray
        J(omega) in s (times the unit of *amplitude*), shape of *omega_rad_s*; equal to
        kww_correlation_time_s at omega = 0.
    """
    t0 = 1e-4 * min(tau_s, 1 / max(np.max(omega_rad_s), 1e-300))
    t1 = tau_s * 50 ** (1 / beta)
    t = np.concatenate([[0.0], np.geomspace(t0, t1, int(1000 * np.log10(t1 / t0)) + 2)])
    return cosine_transform(t, kww(t, amplitude, tau_s, beta), omega_rad_s)


def relaxation_rate(spectral_density, observed, partner, field_T):
    """Compute the dipolar longitudinal relaxation rate R1 of nucleus *observed* by spins *partner*.

    Like spins (P eq. 1; M eq. 3.11 with B = 2/5):
        R1 = (2/5) I(I+1) (mu0/4pi)^2 gamma^4 hbar^2 [J(w) + 4 J(2w)]
    Unlike spins, I observed, S partner (Solomon, Phys. Rev. 99, 559 (1955); M eqs. 3.8 to 3.11, B = 2/15):
        R1 = (2/15) S(S+1) (mu0/4pi)^2 gamma_I^2 gamma_S^2 hbar^2 [J(w_I - w_S) + 3 J(w_I) + 6 J(w_I + w_S)]
    J as in the module docstring (not normalised: J = G(0) J^n). Extreme narrowing, J = sum r^-6 tau:
    (3/2) gamma^4 hbar^2 (mu0/4pi)^2 sum r^-6 tau for like spins 1/2, gamma_I^2 gamma_S^2 hbar^2 (mu0/4pi)^2
    sum r^-6 tau for unlike spins with S = 1/2.

    Parameters
    ----------
    spectral_density : callable
        J(omega_rad_s) in m^-6 s, vectorised over omega.
    observed, partner : str
        Nuclei, keys of constants.GAMMA_RAD_S_T ("H", "F", "P").
    field_T : array_like
        Magnetic field in T.

    Returns
    -------
    ndarray
        R1 in s^-1, shape of *field_T*.
    """
    g_i, g_s = GAMMA_RAD_S_T[observed], GAMMA_RAD_S_T[partner]
    w_i, w_s = g_i * np.asarray(field_T, float), g_s * np.asarray(field_T, float)
    c = (MU0 / (4 * np.pi) * HBAR) ** 2 * g_i**2 * g_s**2
    J = spectral_density
    if observed == partner:
        return 2 / 5 * SPIN[observed] * (SPIN[observed] + 1) * c * (J(w_i) + 4 * J(2 * w_i))
    return 2 / 15 * SPIN[partner] * (SPIN[partner] + 1) * c * (J(np.abs(w_i - w_s)) + 3 * J(w_i) + 6 * J(w_i + w_s))
