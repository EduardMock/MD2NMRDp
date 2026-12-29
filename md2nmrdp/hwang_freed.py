"""Hwang-Freed model of intermolecular dipolar correlation (force-free hard spheres) in reduced units.

u = D' t / d^2, x = k d, w = omega d^2 / D', lam = R / d; D' is the relative diffusion coefficient of the
pair, d the distance of closest approach, R the radius inside which pairs are sampled.

References: L.-P. Hwang, J. H. Freed, J. Chem. Phys. 63, 4017 (1975); P = D. Paschek et al., J. Chem. Phys.
160, 074102 (2024), arXiv:2312.02712v2 numbering, with erratum J. Chem. Phys. 161, 139902 (2024). The
function for pairs that start inside R is derived in specs/hwang-freed-correction.md.
"""
import numpy as np
from scipy.special import spherical_jn, spherical_yn


def _p(x):
    return 81 + 9 * x**2 - 2 * x**4 + x**6


def _integral(u, x_min=0.0, lam=None):
    """Return int_{x_min}^inf e^(-u x^2) x^2/p(x) [1 - x^4 B(x, lam x)/3] dx by the midpoint rule (B = 0 without lam)."""
    width = min(80.0, np.sqrt(60.0 / max(u, 1e-12)))   # e^(-u x^2) < e^(-60) beyond
    dx = min(2e-3, width / 2000, np.pi / (40 * lam) if lam else np.inf)
    x = np.arange(x_min + dx / 2, x_min + width, dx)
    f = np.exp(-u * x**2) * x**2 / _p(x)
    if lam:
        X = lam * x
        B = (spherical_yn(2, x, derivative=True) * spherical_jn(1, X)
             - spherical_jn(2, x, derivative=True) * spherical_yn(1, X)) / X
        f *= 1 - x**4 / 3 * B
    return f.sum() * dx


def correlation(u, start_radius=None):
    """Compute the normalised Hwang-Freed correlation function G^n(u).

    P eqs. 15, 16. With *start_radius*: only pairs that start inside R = start_radius * d, followed without
    a new periodic image (exact, specs/hwang-freed-correction.md, estimator `followed`); still normalised
    by G(0) of the infinite system, so the value at u = 0 is 1 - start_radius^-3.

    Parameters
    ----------
    u : array_like
        Reduced time D' t / d^2.
    start_radius : float, optional
        R / d. None: all pairs (infinite system).

    Returns
    -------
    ndarray
        G^n(u), dimensionless, shape of *u*.
    """
    g = [_integral(ui, lam=start_radius) for ui in np.ravel(u)]
    return 54 / np.pi * np.reshape(g, np.shape(u))


def spectral_density(w):
    """Compute the normalised Hwang-Freed spectral density J^n(w) D'/d^2 in closed form.

    Closed form of the integral P eq. 21 (Hwang and Freed 1975), z = sqrt(2 w):
    (4/9) (1 + 5z/8 + z^2/8) / (1 + z + z^2/2 + z^3/6 + 4z^4/81 + z^5/81 + z^6/648).
    Limits: 4/9 at w = 0 (P eq. 23), 4/9 - (sqrt(2)/6) sqrt(w) for w -> 0 (P eq. 24).

    Parameters
    ----------
    w : array_like
        Reduced angular frequency omega d^2 / D'.

    Returns
    -------
    ndarray
        J^n(w) D'/d^2, dimensionless; multiply by d^2/D' for seconds.
    """
    z = np.sqrt(2 * np.asarray(w, float))
    return 4 / 9 * (1 + 5 * z / 8 + z**2 / 8) / (
        1 + z + z**2 / 2 + z**3 / 6 + 4 * z**4 / 81 + z**5 / 81 + z**6 / 648)


def box_factor(u, half_box, theta=2.53):
    """Compute the correction factor s(u) for correlation functions from minimum-image pair vectors.

    P eqs. 26, 27: s(u) = G^n(u, 0) / G^n(u, x_P), x_P = theta / half_box. Valid up to trusted_time_s.

    Parameters
    ----------
    u : array_like
        Reduced time D' t / d^2.
    half_box : float
        R / d with R = L/2, L the box length.
    theta : float
        Empirical constant of P (random-walker simulations).

    Returns
    -------
    ndarray
        s(u), dimensionless, shape of *u*.
    """
    x_p = theta / half_box
    n0, n_p = _integral(0.0), _integral(0.0, x_p)
    s = [_integral(ui) / n0 * n_p / _integral(ui, x_p) for ui in np.ravel(u)]
    return np.reshape(s, np.shape(u))


def trusted_time_s(box_m, diffusion_m2_s):
    """Return the time up to which box_factor corrects minimum-image data, L^2 / (16 pi D').

    P eqs. 28, 29 with the factor 16 pi of the erratum (item 1); Tony 2026 SI eq. S27.

    Parameters
    ----------
    box_m : float
        Box length L in m.
    diffusion_m2_s : float
        Relative diffusion coefficient D' in m^2 s^-1.

    Returns
    -------
    float
        t_tr in s.
    """
    return box_m**2 / (16 * np.pi * diffusion_m2_s)
