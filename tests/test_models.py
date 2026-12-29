"""Models, fits and temperature superposition (PLAN.md WP13): limits, parameters recovered from synthetic data."""
import numpy as np
import pytest

from md2nmrdp import Profile
from md2nmrdp.models import _profile, bpp, cole_davidson, vft

FIELD_MHZ = np.geomspace(0.01, 400, 200)
TEMPERATURES = [253.0, 268.0, 283.0, 298.0, 318.0, 338.0, 358.0]
VFT = (1.0, 1000.0, 150.0)                       # tau in ps: prefactor, B / K, T0 / K
cd = _profile(cole_davidson)


def profile(R1, R1_err=None, tau_ps=None, tau_err_ps=None):
    """Profile of one H group, one term per temperature: R1 {T: array on FIELD_MHZ}."""
    T = np.array(sorted(R1))
    n = len(T)
    terms = {"temperature_K": T, "nucleus": np.full(n, "H"), "partner_nucleus": np.full(n, "H"),
             "pair": np.full(n, "H-H"), "group": np.full(n, "A"), "partner": np.full(n, "all"),
             "contribution": np.full(n, "inter"), "residue": np.full(n, "liq"), "partner_residue": np.full(n, "liq"),
             "provenance": np.full(n, "synthetic")}
    groups = {"group": np.array(["A"]), "nucleus": np.array(["H"]), "residue": np.array(["liq"]), "spins": np.array([10])}
    corrections = {"T/K": T, "pair": terms["pair"], "group": terms["group"], "partner": terms["partner"],
                   "contribution": terms["contribution"],
                   "tau/ps": np.array(tau_ps if tau_ps is not None else np.full(n, np.nan), float),
                   "error/ps": np.array(tau_err_ps if tau_err_ps is not None else np.full(n, np.nan), float)}
    err = np.array([R1_err[t] for t in T]) if R1_err else np.full((n, len(FIELD_MHZ)), np.nan)
    return Profile(FIELD_MHZ, np.array([R1[t] for t in T]), err, terms, groups, corrections)


def test_cole_davidson_limits():
    w = np.geomspace(1e6, 1e12, 50)
    assert np.allclose(cole_davidson(w, 1e-9, 1.0), bpp(w, 1e-9), rtol=1e-12)
    assert cole_davidson(0.0, 1e-9, 0.4) == pytest.approx(0.4e-9)
    assert cole_davidson(1e-3, 1e-9, 0.4) == pytest.approx(0.4e-9, rel=1e-12)
    # extreme narrowing: R1 -> R1_0, and the BPP high-field tail R1 -> R1_0 (1 + 4/4) / (5 (omega tau)^2)
    assert cd(1e-6, 3.0, 800.0, 0.4) == pytest.approx(3.0, rel=1e-9)
    w_tau = 2 * np.pi * 1e10 * 1e6 * 800e-12
    assert _profile(bpp)(1e10, 3.0, 800.0) == pytest.approx(3.0 * 2 / (5 * w_tau**2), rel=1e-6)


@pytest.mark.parametrize("model, truth", [("bpp", {"R1_0_per_s": 2.0, "tau_ps": 812.0}),
                                          ("cole-davidson", {"R1_0_per_s": 2.0, "tau_ps": 812.0, "beta": 0.41})])
def test_fit_recovers_parameters_within_uncertainty(model, truth):
    exact = (_profile(bpp) if model == "bpp" else cd)(FIELD_MHZ, *truth.values())
    err = 0.02 * exact
    noisy = exact + np.random.default_rng(1).normal(0, err)
    fit = profile({298.0: noisy}, {298.0: err}).sel(nucleus="H", temperature=298).fit(model)
    for name, value in truth.items():
        got, sigma = fit.parameters[name]
        assert abs(got - value) < 3 * sigma, (name, got, sigma)
        assert sigma < 0.1 * value
    assert fit(FIELD_MHZ) == pytest.approx(exact, rel=0.02)


def test_fit_without_errors_uses_relative_weights():
    exact = cd(FIELD_MHZ, 2.0, 812.0, 0.41)
    fit = profile({298.0: exact}).fit("cole-davidson")
    assert fit.parameters["tau_ps"][0] == pytest.approx(812.0, rel=1e-6)
    assert fit.parameters["beta"][0] == pytest.approx(0.41, rel=1e-6)


def test_vft_round_trip():
    T = np.array(TEMPERATURES)
    tau = vft(T, *VFT)
    err = 0.01 * tau
    noisy = tau + np.random.default_rng(2).normal(0, err)
    series = profile({t: np.ones(len(FIELD_MHZ)) for t in T}, tau_ps=noisy, tau_err_ps=err).correlation_times()
    assert list(series["T/K"]) == TEMPERATURES
    fit = series.fit("vft")
    for name, value in zip(("prefactor", "B_K", "T0_K"), VFT):
        got, sigma = fit.parameters[name]
        assert abs(got - value) < 3 * sigma, (name, got, sigma)
    assert vft(T, *(v for v, _ in fit.parameters.values())) == pytest.approx(tau, rel=0.03)


def test_superposition_collapses_profiles_of_one_master_curve():
    """R1(nu, T) = a_T R1(nu a_T, T_ref) with tau(T) from VFT and R1_0 proportional to tau (G(0) fixed): the shift
    factors are found from the overlap of nu R1 alone and equal tau(T) / tau(T_ref)."""
    tau = {T: vft(T, *VFT) for T in TEMPERATURES}
    R1 = {T: cd(FIELD_MHZ, 0.005 * tau[T], tau[T], 0.5) for T in TEMPERATURES}
    sup = profile(R1).superpose(298.0)
    assert sup["shift"] == pytest.approx([tau[T] / tau[298.0] for T in TEMPERATURES], rel=2e-4)
    x_ref, y_ref = sup.curves[298.0]
    for T, (x, y) in sup.curves.items():
        inside = (x >= x_ref[0]) & (x <= x_ref[-1])
        assert np.interp(np.log(x[inside]), np.log(x_ref), y_ref) == pytest.approx(y[inside], rel=5e-3)
    fit = sup.fit("vft")                                                  # shift = tau / tau(298): same B and T0
    assert fit.parameters["B_K"][0] == pytest.approx(VFT[1], rel=0.02)
    assert fit.parameters["T0_K"][0] == pytest.approx(VFT[2], rel=0.02)
    assert sup.plot() is not None and fit.plot() is not None


def test_refusals():
    p = profile({298.0: cd(FIELD_MHZ, 2.0, 812.0, 0.41), 318.0: cd(FIELD_MHZ, 1.0, 400.0, 0.41)})
    with pytest.raises(ValueError, match="valid are bpp, cole-davidson"):
        p.sel(temperature=298).fit("vft")
    with pytest.raises(ValueError, match="valid are vft"):
        p.correlation_times().fit("bpp")
    with pytest.raises(ValueError, match="valid are 298, 318"):
        p.superpose(300)
    two = Profile(p.field_MHz, np.r_[p._R1, p._R1], np.r_[p._err, p._err],
                  {k: np.r_[v, v] for k, v in p.terms.items()} | {"pair": np.array(["H-H", "H-H", "H-F", "H-F"])},
                  p.groups_table, {k: np.r_[v, v] for k, v in p._corrections.items()}
                  | {"pair": np.array(["H-H", "H-H", "H-F", "H-F"])})
    with pytest.raises(ValueError, match="one term per temperature"):
        two.correlation_times()


def test_parameter_at_its_bound_warns():
    with pytest.warns(UserWarning, match="beta at the bound"):
        profile({298.0: _profile(bpp)(FIELD_MHZ, 2.0, 812.0)}).fit("cole-davidson")
