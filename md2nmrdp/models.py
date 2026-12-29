"""Model functions of relaxation dispersion and of its temperature dependence, fits with uncertainties, and the
temperature superposition of profiles.

Spectral densities j(omega) are normalised to the correlation function, in s; a profile model is
R1(nu) = R1_0 [j(omega) + 4 j(2 omega)] / (5 j(0)), omega = 2 pi nu, the like-spin form of the dipolar rate (BPP
1948; spectral.relaxation_rate), with R1_0 the extreme-narrowing limit. Fits are least squares
(`scipy.optimize.curve_fit`) weighted by the errors of the data where all are known, else by the relative
deviation; the uncertainty of a parameter is the square root of the diagonal of the covariance (scaled by the
residuals in the relative case). References: M = Mock, master thesis, University of Rostock (2022).
"""
import warnings

import numpy as np
from scipy.optimize import curve_fit, minimize_scalar

from .profile import Table


def bpp(omega_rad_s, tau_s):
    """Return the BPP (Debye) spectral density tau / (1 + omega^2 tau^2) in s.

    Bloembergen, Purcell, Pound, Phys. Rev. 73, 679 (1948).
    """
    return tau_s / (1 + (np.asarray(omega_rad_s, float) * tau_s) ** 2)


def cole_davidson(omega_rad_s, tau_s, beta):
    """Return the Cole-Davidson spectral density sin(beta arctan(omega tau)) / (omega (1 + omega^2 tau^2)^(beta/2)) in s.

    Equal to beta tau at omega = 0 and to `bpp` at beta = 1. Davidson, Cole, J. Chem. Phys. 19, 1484 (1951); as a
    spectral density: Beckmann, Phys. Rep. 171, 85 (1988).
    """
    w = np.asarray(omega_rad_s, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        j = np.sin(beta * np.arctan(w * tau_s)) / (w * (1 + (w * tau_s) ** 2) ** (beta / 2))
    return np.where(w == 0, beta * tau_s, j)


def vft(T_K, prefactor, B_K, T0_K):
    """Return the Vogel-Fulcher-Tammann law prefactor exp(B / (T - T0)) (M eq. 3.3); prefactor in the unit of the
    quantity (tau, viscosity, a shift factor)."""
    return prefactor * np.exp(B_K / (np.asarray(T_K, float) - T0_K))


def _profile(j):
    """R1(field_MHz) of the spectral density *j* (module docstring); tau in ps."""
    def f(field_MHz, R1_0_per_s, tau_ps, *shape):
        w, tau = 2 * np.pi * np.asarray(field_MHz, float) * 1e6, tau_ps * 1e-12
        return R1_0_per_s * (j(w, tau, *shape) + 4 * j(2 * w, tau, *shape)) / (5 * j(0.0, tau, *shape))
    return f


def _profile_guess(field_MHz, R1, n):
    """R1_0 from the lowest field, tau from where R1 has fallen to half of it, beta 0.5."""
    R1_0 = R1[np.argmin(field_MHz)]
    half = field_MHz[R1 < R1_0 / 2]
    tau_ps = 1e12 / (2 * np.pi * 1e6 * (half.min() if len(half) else field_MHz.max()))
    return [R1_0, tau_ps, 0.5][:n]


def _vft_guess(T_K, y):
    """T0 at 3/4 of the lowest temperature, prefactor and B from the straight line ln y = ln A + B / (T - T0)."""
    T0 = 0.75 * T_K.min()
    B, ln_A = np.polyfit(1 / (T_K - T0), np.log(y), 1)
    return [np.exp(ln_A), B, T0]


# name -> function, parameters, x column, first guess, bounds
MODELS = {
    "bpp": (_profile(bpp), ("R1_0_per_s", "tau_ps"), "field_MHz", lambda x, y: _profile_guess(x, y, 2),
            ([0, 0], [np.inf, np.inf])),
    "cole-davidson": (_profile(cole_davidson), ("R1_0_per_s", "tau_ps", "beta"), "field_MHz",
                      lambda x, y: _profile_guess(x, y, 3), ([0, 0, 0.01], [np.inf, np.inf, 1])),
    "vft": (vft, ("prefactor", "B_K", "T0_K"), "T/K", _vft_guess, None),
}


def fit(model, x, y, y_err, x_name):
    """Fit *model* to y(x) and return a `Fit`.

    Parameters
    ----------
    model : str
        A key of `MODELS` whose x column is *x_name*.
    x, y, y_err : ndarray
        Data and the standard errors of y (nan where unknown).
    x_name : str
        "field_MHz" (profiles) or "T/K" (temperature series).

    Raises
    ------
    ValueError
        *model* is not a model of *x_name* data (the message lists the valid ones).
    """
    valid = [m for m, v in MODELS.items() if v[2] == x_name]
    if model not in valid:
        raise ValueError(f"model {model!r}: valid are {', '.join(valid)}")
    f, names, guess, bounds = (MODELS[model][k] for k in (0, 1, 3, 4))
    x, y, y_err = (np.asarray(a, float) for a in (x, y, y_err))
    known = bool(np.all(np.isfinite(y_err) & (y_err > 0)))
    p0 = guess(x, y)
    if bounds is None:                                                   # vft: T0 below the lowest temperature
        bounds = ([0, -np.inf, 0], [np.inf, np.inf, x.min() * (1 - 1e-9)])
    p, cov = curve_fit(f, x, y, p0=p0, sigma=y_err if known else np.abs(y), absolute_sigma=known, bounds=bounds,
                       maxfev=20000)
    if stuck := [n for n, v, lo, hi in zip(names, p, *bounds) if np.isclose(v, lo, rtol=1e-3, atol=0)
                 or np.isclose(v, hi, rtol=1e-3, atol=0)]:
        warnings.warn(f"{model} fit: {', '.join(stuck)} at the bound of its range (beta = 1: BPP; "
                      "else the model does not describe these data); its uncertainty is not meaningful")
    return Fit(model, dict(zip(names, zip(p.tolist(), np.sqrt(np.diag(cov)).tolist()))), x, y, y_err, x_name)


class Fit:
    """A fitted model: ``parameters`` {name: (value, uncertainty)}, the data ``x``, ``y``, ``y_err``; call it to
    evaluate the model."""

    def __init__(self, model, parameters, x, y, y_err, x_name):
        self.model, self.parameters, self.x, self.y, self.y_err, self.x_name = model, parameters, x, y, y_err, x_name

    def __call__(self, x):
        return MODELS[self.model][0](x, *(v for v, _ in self.parameters.values()))

    def __repr__(self):
        return f"{self.model} fit of {len(self.x)} points: " + ", ".join(
            f"{k} = {v:.4g} +- {e:.2g}" for k, (v, e) in self.parameters.items())

    def curve(self):
        """Return the model on 200 points across the data (log-spaced for fields): x, y."""
        lo, hi = self.x.min(), self.x.max()
        x = np.geomspace(lo, hi, 200) if self.x_name == "field_MHz" else np.linspace(lo, hi, 200)
        return x, self(x)

    def plot(self):
        """Plot data and model; return the matplotlib figure."""
        from .plotting import fit_figure
        return fit_figure(self)


class TemperatureSeries(Table):
    """One quantity against temperature: columns T/K, the quantity and (optional) its error."""

    def fit(self, model):
        """Fit *model* ("vft") to the quantity against T/K; return a `Fit`."""
        cols = list(self.values())
        return fit(model, cols[0], cols[1], cols[2] if len(cols) > 2 else np.full(len(cols[0]), np.nan), "T/K")


class Superposition(TemperatureSeries):
    """Shift factors a_T = tau(T) / tau(T_ref) of a profile (columns T/K, shift) and its master curve: for each
    temperature ``curves[T]`` = (nu a_T in MHz, nu R1 in MHz s^-1)."""

    def __init__(self, columns, curves, T_ref):
        super().__init__(columns)
        self.curves, self.T_ref = curves, T_ref

    def plot(self):
        """Plot the master curve nu R1 against nu a_T; return the matplotlib figure."""
        from .plotting import master_curve
        return master_curve(self)


def superpose(field_MHz, R1_per_s, T_ref):
    """Find the shift factor of each temperature that lays its profile onto the profile at *T_ref*.

    Master curve (time-temperature superposition, M eqs. 4.1, 4.2): if G(t, T) = G(t / a_T, T_ref) with G(0)
    independent of T, then R1(nu, T) = a_T R1(nu a_T, T_ref), so nu R1 is one function of nu a_T. log a_T is found
    by least squares of log(nu R1) on the overlap of two neighbouring temperatures (grid of 0.01 decade, then
    refined); temperatures away from T_ref are chained through their neighbours. The 2023 code took a_T from a VFT
    viscosity law instead (eta(T) / eta(T_ref)); here a_T comes from the profiles alone.

    Parameters
    ----------
    field_MHz : ndarray
        Larmor frequencies in MHz.
    R1_per_s : dict
        Temperature in K -> R1 in s^-1 on *field_MHz*.
    T_ref : float
        Reference temperature in K, a key of *R1_per_s*.

    Returns
    -------
    Superposition

    Raises
    ------
    ValueError
        *T_ref* is not one of the temperatures, or two neighbouring profiles do not overlap in nu R1 over at
        least half of the fields.
    """
    temperatures = sorted(R1_per_s)
    if T_ref not in temperatures:
        raise ValueError(f"T_ref={T_ref}: valid are {', '.join(f'{T:g}' for T in temperatures)}")
    x = np.log10(field_MHz)
    y = {T: np.log10(field_MHz * R1_per_s[T]) for T in temperatures}
    span = x[-1] - x[0]

    def mismatch(s, T, neighbour):                                     # profile T moved by s decades onto neighbour
        inside = (x + s >= x[0]) & (x + s <= x[-1])
        if inside.sum() < len(x) / 2:
            return np.inf
        return np.mean((y[T][inside] - np.interp(x[inside] + s, x, y[neighbour])) ** 2)

    log_a = {T_ref: 0.0}
    i = temperatures.index(T_ref)
    for T, neighbour in [*zip(temperatures[i + 1:], temperatures[i:]), *zip(temperatures[i - 1::-1] if i else [],
                                                                               temperatures[i:0:-1])]:
        grid = np.arange(-span, span, 1e-2)
        best = grid[np.argmin([mismatch(s, T, neighbour) for s in grid])]
        s = minimize_scalar(mismatch, bounds=(best - 1e-2, best + 1e-2), args=(T, neighbour), method="bounded").x
        if not np.isfinite(mismatch(s, T, neighbour)):
            raise ValueError(f"{T:g} K and {neighbour:g} K: the profiles do not overlap in nu R1; widen fields_MHz")
        log_a[T] = log_a[neighbour] + s
    a = {T: 10 ** log_a[T] for T in temperatures}
    curves = {T: (field_MHz * a[T], field_MHz * R1_per_s[T]) for T in temperatures}
    return Superposition({"T/K": np.array(temperatures, float), "shift": np.array([a[T] for T in temperatures])},
                         curves, T_ref)
