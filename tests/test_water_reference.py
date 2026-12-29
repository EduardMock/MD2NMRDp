"""Water reference: md2nmrdp reproduces the spectral densities of FreeDRelax (Paschek 2024).

Inputs and outputs are the water example of FreeDRelax, `R1_R2_comb/example/` (8192 TIP4P/2005,
273 and 298 K), fetched by `bash tests/data/fetch_freedrelax.sh` (GPL-3, not in git). Parameters
are those of its `mkit.sh`. FreeDRelax units: t in ps, D' in nm^2/ps, d in nm, omega in 10^6 rad/s
(column header "omega (MHz)"), J in ps; column 2 of `Jomega_*.dat` is the total J.

Inter: J = (d^2/D') J^n_HF(omega d^2/D') + scale * int_0^t_tr dG cos(omega t) dt  (P eqs. 39 to 41).
Intra: J = J_KWW(omega) + int_0^5ps dG cos(omega t) dt                            (P eqs. 42, 43).

Tolerance 1 % (PLAN WP3), for omega < 1e11 rad/s (all NMR fields). FreeDRelax integrates with
fixed-step rules: the KWW sum weights t = 0 with 0.5 instead of A/2 (+4e-4 relative), the difference
with a trapezoid of dG cos. Measured agreement: 5e-4 at most. Above 1e11 rad/s (omega d^2/D' > 1)
its Hwang-Freed quadrature stops at x = 10/sqrt(omega d^2/D') and loses most of the integral
(J_HF 50 times too low at 7e12 rad/s); the closed form used here has no such cut.
"""
from pathlib import Path

import numpy as np
import pytest

from md2nmrdp import hwang_freed, spectral

DATA = Path(__file__).parent / "data" / "freedrelax" / "R1_R2_comb" / "example"
if not DATA.is_dir():
    pytest.skip("FreeDRelax data missing: run `bash tests/data/fetch_freedrelax.sh`", allow_module_level=True)

PS = 1e-12
RTOL = 0.01
OMEGA_MAX_RAD_S = 1e11
INTER = {273: dict(D_nm2_ps=2.22e-3, d_nm=0.192, scale=1.344),     # r1_inter/mkit.sh
         298: dict(D_nm2_ps=4.62e-3, d_nm=0.193, scale=1.1967)}
INTRA = {273: dict(amplitude=0.799, tau_ps=6.30, beta=0.884),      # r1_intra/mkit.sh
         298: dict(amplitude=0.772, tau_ps=3.03, beta=0.907)}


def _reference(path):
    """Angular frequencies in rad/s and total J in s of a FreeDRelax Jomega file, below OMEGA_MAX_RAD_S."""
    omega, j = np.loadtxt(path, usecols=(0, 1), unpack=True)
    keep = omega * 1e6 < OMEGA_MAX_RAD_S
    return omega[keep] * 1e6, j[keep] * PS


def _assert_close(ours, theirs, omega):
    dev = np.abs(ours / theirs - 1)
    k = dev.argmax()
    assert dev[k] < RTOL, f"max deviation {dev[k]:.2e} at omega = {omega[k]:.3e} rad/s"


@pytest.mark.parametrize("T", [273, 298])
def test_inter(T):
    p = INTER[T]
    omega, theirs = _reference(DATA / "r1_inter" / f"Jomega_inter_{T}.dat")
    t_ps, dg = np.loadtxt(DATA / "r1_inter" / f"diff_{T}.dat", unpack=True)
    tau_s = p["d_nm"] ** 2 / p["D_nm2_ps"] * PS                    # d^2 / D'
    ours = tau_s * hwang_freed.spectral_density(omega * tau_s) \
        + p["scale"] * spectral.cosine_transform(t_ps * PS, dg, omega)
    _assert_close(ours, theirs, omega)


@pytest.mark.parametrize("T", [273, 298])
def test_intra(T):
    p = INTRA[T]
    omega, theirs = _reference(DATA / "r1_intra" / f"Jomega_intra_{T}.dat")
    t_ps, dg = np.loadtxt(DATA / "r1_intra" / f"diff_{T}.dat", unpack=True, max_rows=501)   # head -501: t <= 5 ps
    ours = spectral.kww_spectral_density(omega, p["amplitude"], p["tau_ps"] * PS, p["beta"]) \
        + spectral.cosine_transform(t_ps * PS, dg, omega)
    _assert_close(ours, theirs, omega)
