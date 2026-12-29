"""One observed nucleus, three baths: how strongly 1H, 19F and 31P spins relax their neighbours.

A model liquid, no simulation: Hwang-Freed diffusion with the same distance, diffusion and spin density for every
bath, so that only the nuclei differ. Writes docs/assets/spin_baths.png.
Run: python examples/spin_baths/model_baths.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from md2nmrdp import hwang_freed, spectral
from md2nmrdp.constants import GAMMA_RAD_S_T
from md2nmrdp.plotting import LABEL, STYLE

d, D, density = 0.3e-9, 2e-11, 40e27                       # m, m^2 s^-1, spins per m^3 of each bath
BATH = {"H": ("#0C5DA5", "-"), "F": ("#FF2C00", (0, (4, 1.5))), "P": ("#845B97", (0, (1, 1)))}   # paper colours

tau = d**2 / D
G0 = 4 * np.pi * density / (3 * d**3)                      # uniform spins beyond the distance d


def J(omega):
    return G0 * tau * hwang_freed.spectral_density(omega * tau)


field_MHz = np.geomspace(0.01, 1000, 200)                  # Larmor frequency of the observed nucleus
plt.style.use(STYLE)
fig, axes = plt.subplots(1, 3, figsize=(17.1 / 2.54, 6 / 2.54), sharey=True)
for ax, observed in zip(axes, BATH):
    field_T = 2 * np.pi * field_MHz * 1e6 / GAMMA_RAD_S_T[observed]
    for partner, (colour, style) in BATH.items():
        ax.plot(field_MHz, spectral.relaxation_rate(J, observed, partner, field_T), color=colour, ls=style,
                label=f"{LABEL[partner]} bath")
    ax.set(xscale="log", yscale="log", xlabel=f"$\\nu$({LABEL[observed]}) / MHz")
    ax.set_title(f"{LABEL[observed]} observed")
axes[0].set_ylabel("$R_1$ / s$^{-1}$")
axes[0].legend(loc="lower left")
fig.savefig(Path(__file__).resolve().parents[2] / "docs/assets/spin_baths.png", dpi=300)
