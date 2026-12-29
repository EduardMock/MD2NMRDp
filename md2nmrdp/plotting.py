"""Figures of profiles and measured data. Computes nothing: every number comes from `Profile` and `FFC`.

All figures use the style of the PCCP papers; for your own: ``plt.style.use(md2nmrdp.plotting.STYLE)``.
"""
from functools import wraps
from pathlib import Path

import numpy as np

from .experiment import ISOTOPES

LABEL = {nucleus: f"$^{{{iso[:-len(nucleus)]}}}${nucleus}" for iso, nucleus in ISOTOPES.items()}   # "$^{1}$H"
STYLE = Path(__file__).with_name("pccp.mplstyle")
CM = 1 / 2.54


def _styled(figure):
    """Draw the figure of the function *figure* in STYLE, without changing the settings of the user."""
    @wraps(figure)
    def styled(*args, **kwargs):
        import matplotlib.pyplot as plt
        with plt.style.context(STYLE):
            return figure(*args, **kwargs)
    return styled


@_styled
def profiles(profile, experiment=None):
    """Plot R1 of each nucleus on its own Larmor-frequency axis, one colour per temperature.

    Lines are the simulated total R1, open circles (equal size) with error bars the measured R1 of *experiment*
    at the same nucleus and temperature.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    nuclei, temperatures = profile.nuclei, profile.temperatures_K
    fig, axes = plt.subplots(1, len(nuclei), figsize=(8.3 * CM * len(nuclei), 6.6 * CM), squeeze=False)
    colours = dict(zip(temperatures, plt.cm.viridis(np.linspace(0, 0.85, len(temperatures)))))
    for ax, nucleus in zip(axes[0], nuclei):
        for T in sorted(set(profile.terms["temperature_K"][profile.terms["nucleus"] == nucleus].tolist())):
            p = profile.sel(nucleus=nucleus, temperature=T)
            ax.plot(p.field_MHz, p.R1_per_s, color=colours[T], label=f"{T:g} K MD")
            m = experiment._mask(nucleus, T) if experiment is not None else []
            if np.any(m):
                ax.errorbar(experiment.field_MHz[m], experiment.R1_per_s[m], experiment.R1_err_per_s[m], fmt="o",
                            mfc="none", color=colours[T], label=f"{T:g} K FFC")
        ax.set(xscale="log", yscale="log", xlabel=f"$\\nu$({LABEL[nucleus]}) / MHz",
               ylabel=f"$R_1$({LABEL[nucleus]}) / s$^{{-1}}$")
        ax.legend()
    return fig


@_styled
def fit_figure(fit):
    """Plot the data of a `models.Fit` (open circles of equal size, error bars where known) and its model curve.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.3 * CM, 6.6 * CM))
    ax.errorbar(fit.x, fit.y, np.where(np.isfinite(fit.y_err), fit.y_err, 0), fmt="o", mfc="none",
                color="k", label="data")
    ax.plot(*fit.curve(), color="C0", label=fit.model)
    profile = fit.x_name == "field_MHz"
    ax.set(xscale="log" if profile else "linear", yscale="log", xlabel=r"$\nu$ / MHz" if profile else "$T$ / K",
           ylabel="$R_1$ / s$^{-1}$" if profile else "")
    ax.legend()
    return fig


@_styled
def master_curve(superposition):
    """Plot nu R1 against nu a_T for each temperature of a `models.Superposition`, one colour per temperature.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.3 * CM, 6.6 * CM))
    curves = superposition.curves
    colours = plt.cm.viridis(np.linspace(0, 0.85, len(curves)))
    for (T, (x, y)), c in zip(curves.items(), colours):
        ax.plot(x, y, color=c, label=f"{T:g} K")
    ax.set(xscale="log", yscale="log", xlabel=f"$\\nu\\,a_T$ / MHz ($T_\\mathrm{{ref}}$ = {superposition.T_ref:g} K)",
           ylabel=r"$\nu R_1$ / MHz s$^{-1}$")
    ax.legend()
    return fig
