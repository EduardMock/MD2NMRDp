"""Water at 273 and 298 K: the 1H profile split into its intra- and intermolecular part, next to experiment.

Runs in seconds without a trajectory. Writes docs/assets/water_profile.png and water_dynamics.png.
Run: python examples/water/quickstart.py
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from md2nmrdp import NMRD, hwang_freed, spectral
from md2nmrdp.correlation import load
from md2nmrdp.plotting import STYLE

here = Path(__file__).resolve().parent
assets = here.parents[1] / "docs/assets"
BLUE = "#0C5DA5"                                          # H-H in the colours of the paper
LINES = {"total": ("k", "-"), "intra": (BLUE, "-"), "inter": (BLUE, (0, (3.2, 1.8)))}

# Profile
profile = NMRD(here / "quickstart.yaml").run()
tables = {T: profile.sel(nucleus="H", temperature=T).table(split="contribution") for T in (273, 298)}
with open(here / "experiment.csv") as f:
    measured = [(int(r["T_K"]), r["contribution"], float(r["field_MHz"]), float(r["R1_per_s"]))
                for r in csv.DictReader(line for line in f if line[0] != "#")]

print("T/K   R1 / s^-1   nu/MHz   md2nmrdp   experiment   ratio")
for T, part, nu, e in measured:
    md = np.interp(nu, tables[T]["field/MHz"], tables[T][part])
    print(f"{T}   {part:9s}   {nu:6.0f}   {md:8.3f}   {e:10.3f}   {md / e:5.2f}")

plt.style.use(STYLE)

# Decomposed profiles with experiment
fig, axes = plt.subplots(1, 2, figsize=(17.1 / 2.54, 6.4 / 2.54))
for ax, (T, t) in zip(axes, tables.items()):
    top = 1.3 * t["total"][0]
    ax.axvspan(0.01, 40, color="0.94", lw=0)
    for part, (colour, style) in LINES.items():
        ax.plot(t["field/MHz"], t[part], color=colour, ls=style)
        ax.text(0.016, t[part][0] + 0.015 * top, part, va="bottom", fontsize=7)
    for at, part, nu, e in measured:
        if at == T:
            colour = LINES[part][0]
            ax.plot(nu, e, "o", ms=4, mfc=colour if part == "total" else "white", color=colour, zorder=3)
    ax.text(0.95, 0.93, f"{T} K", transform=ax.transAxes, ha="right", va="top")
    ax.set(xscale="log", xlim=(0.01, 1e5), ylim=(0, top), xlabel=r"$\nu$($^{1}$H) / MHz", ylabel=r"$R_1$($^{1}$H) / s$^{-1}$")
axes[1].plot([], [], "k-", label="MD, TIP4P/2005")
axes[1].plot([], [], "o", ms=4, color="k", label="measured")
axes[1].plot([], [], "o", ms=4, mfc="white", color=BLUE, label="derived from mixtures")
axes[1].legend(loc="lower left")
for ax, label in zip(axes, "ab"):
    ax.text(-0.02, 1.02, f"({label})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
fig.savefig(assets / "water_profile.png", dpi=300)

# What the 298 K profile is made of: G(t) with its models, and the mean square displacement
c = load(here / "data/298K/nmrd.npz")["nvt"]
rows = {p: k for k, p in enumerate(c.contribution)}
value = {p: {k: v[-1] for k, v in profile.corrections(contribution=p).table().items()} for p in rows}
t_ps, G = c.t_s * 1e12, {p: np.nanmean(c.g_m6[k], 0) / np.nanmean(c.g0_m6[k]) for p, k in rows.items()}
fig, axes = plt.subplots(1, 3, figsize=(17.1 / 2.54, 5.6 / 2.54))
s = np.geomspace(0.1, 100, 80)
kww = spectral.kww(s, value["intra"]["A"], value["intra"]["tau_K/ps"], value["intra"]["beta"])
d, D = value["inter"]["d/nm"] * 1e-9, value["inter"]["D'/1e-11 m2/s"] * 1e-11
u = np.geomspace(0.1, 2500, 80)
hf = hwang_freed.correlation(D * u * 1e-12 / d**2)
for ax, part, x, model, name, lim in ((axes[0], "intra", s, kww, "KWW", (1e-4, 2)),
                                      (axes[1], "inter", u, hf, "Hwang-Freed", (1e-6, 2))):
    keep = np.unique(np.searchsorted(t_ps, np.geomspace(0.01, x[-1] if part == "intra" else 1000, 32)).clip(max=len(t_ps) - 1))
    ax.plot(t_ps[keep], G[part][keep], "o", ms=3, mfc="white", color=BLUE, label="MD")
    ax.plot(x, model, "k-", label=name)
    ax.set(xscale="log", yscale="log", ylim=lim, xlabel="$t$ / ps", ylabel=f"$G_\\mathrm{{{part}}}(t)$ / $G_\\mathrm{{{part}}}(0)$")
    ax.legend(loc="lower left")
msd = c.msd_m2[0].mean(0) * 1e18
D_ns = c.diffusion_m2_s[0].mean() * 1e9
keep = np.unique(np.searchsorted(c.msd_t_s, np.geomspace(2e-13, c.msd_t_s[-1], 25)).clip(max=len(msd) - 1))
axes[2].plot(c.msd_t_s[keep] * 1e12, msd[keep], "o", ms=3, mfc="white", color=BLUE, label="MD")
axes[2].plot(u, 6 * D_ns * 1e-3 * u, "k-", label="$6Dt$")
axes[2].text(0.95, 0.06, f"$D$ = {D_ns:.2f}" r"$\times 10^{-9}$ m$^2$ s$^{-1}$", transform=axes[2].transAxes, ha="right")
axes[2].set(xscale="log", yscale="log", xlabel="$t$ / ps", ylabel="MSD / nm$^2$")
axes[2].legend(loc="upper left")
for ax, label in zip(axes, "abc"):
    ax.text(-0.02, 1.02, f"({label})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
fig.savefig(assets / "water_dynamics.png", dpi=300)
