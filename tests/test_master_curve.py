"""Master curve of the difference function in reduced time u = D't/d^2 (PLAN.md WP12, finding A2).

Synthetic liquid: G^n = exact followed Hwang-Freed function + A exp(-u/u0) at every temperature, D' Arrhenius.
Test system (skips without data): leave-one-out at 298, 318, 338 K and the profiles at 253 and 268 K; run with -s to
see the tables: MPLBACKEND=Agg python -m pytest tests/test_master_curve.py -s
"""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from md2nmrdp import NMRD, Profile
from md2nmrdp import hwang_freed as hf
from md2nmrdp.correlation import load, save
from md2nmrdp.profile import KEY, NotConvergedError, _master, _transfer
from test_profile import RHO, R_M, correlations, rate, row

D_M, U0 = 0.3e-9, 1.0                       # distance of closest approach, decay of the difference in reduced time
DATA = Path(__file__).parent / "data" / "p222h_ntf2"


def D_self(T):
    return 1e-10 * np.exp(-2000 * (1 / T - 1 / 300))


def liquid(T, A, run_over):
    """One run at *T* whose G^n is G^n_R(u) + A exp(-u/U0), run_over times d^2/D' long."""
    x = D_M**2 / (2 * D_self(T))
    t = np.r_[0, np.geomspace(1e-4 * x, run_over * x / 4, 300)]
    rho = RHO["A"] + RHO["B"]
    G0 = 4 * np.pi * rho / (3 * D_M**3)
    g = G0 * (hf.correlation(t / x, start_radius=R_M / D_M) + A * np.exp(-t / x / U0))
    c = correlations([row("all", "all", "inter", g, G0, rho=rho, r_max=R_M)], run_s=run_over * x, t_s=t)
    return dataclasses.replace(c, temperature_K=float(T), diffusion_m2_s=np.array([[D_self(T)]]))


def nmrd(root, runs, correction):
    for T, c in runs.items():
        (root / f"{T}K").mkdir(exist_ok=True)
        save(root / f"{T}K" / "nmrd.npz", [c])
    (root / "nmrd.yaml").write_text(
        f"root: .\nsystem: synthetic\nresidues: {{liq: LIQ}}\npairs: [\"H-H\"]\ntemperatures: {list(runs)}\n"
        f"runs: [nvt]\nfields_MHz: {{min: 0.01, max: 400, n: 30}}\ncorrection: {{intra: none, {correction}}}\n")
    return NMRD(root / "nmrd.yaml")


def exact(T, A=-0.1, D_scale=1.0):
    """tau in s and R1 in s^-1 of the synthetic liquid: J^n = J^n_HF + A tau0 / (1 + omega^2 tau0^2)."""
    D = 2 * D_self(T) * D_scale
    x, G0 = D_M**2 / D, 4 * np.pi * (RHO["A"] + RHO["B"]) / (3 * D_M**3)
    tau0 = U0 * x
    return (4 / 9 + A * U0) * x, rate(lambda w: G0 * (x * hf.spectral_density(w * x) + A * tau0 / (1 + (w * tau0)**2)))


def test_a_short_run_is_continued_by_the_master_curve(tmp_path):
    runs = {280: liquid(280, -0.1, 5), 300: liquid(300, -0.095, 100), 320: liquid(320, -0.1, 100),
            340: liquid(340, -0.105, 100)}
    with pytest.raises(NotConvergedError, match="correction.master_curve"):
        nmrd(tmp_path, runs, "").run()
    p = nmrd(tmp_path, runs, "master_curve: [300, 320, 340]").run()
    k = p.corrections(temperature=280).table()
    tau, R1 = exact(280)
    assert k["converged"][0] == "transferred" and "TRANSFERRED" in p.sel(temperature=280).provenance
    assert k["tau/ps"][0] == pytest.approx(tau * 1e12, rel=2e-3)
    np.testing.assert_allclose(p.sel(nucleus="H", temperature=280).R1_per_s, R1, rtol=5e-3)
    x = D_M**2 / (2 * D_self(280))
    spread = 0.005 * U0 * np.exp(-1.25 / U0) * x * 1e12          # std over the master curves of A beyond u = 5/4
    assert spread <= k["error/ps"][0] < spread + 0.01 * tau * 1e12
    assert (p.sel(nucleus="H", temperature=280).R1_err_per_s > 0).all()
    own = nmrd(tmp_path, runs, "accept_unconverged: [280]").run().corrections(temperature=280).table()
    assert abs(own["tau/ps"][0] / (tau * 1e12) - 1) > 0.03                   # the run alone is too short


def test_at_a_temperature_that_was_not_simulated(tmp_path):
    runs = {T: liquid(T, -0.1, 100) for T in (300, 320, 340, 360)}
    p = nmrd(tmp_path, runs, "master_curve: [300, 320, 340, 360]").run()
    q = p.at(temperature=330)
    tau, R1 = exact(330)
    assert q.temperatures_K == [330.0] and q.corrections().table()["converged"][0] == "transferred"
    assert q.corrections().table()["tau/ps"][0] == pytest.approx(tau * 1e12, rel=2e-3)
    np.testing.assert_allclose(q.sel(nucleus="H").R1_per_s, R1, rtol=5e-3)
    p.save(tmp_path / "results")
    np.testing.assert_array_equal(Profile.load(tmp_path / "results").at(temperature=330).sel(nucleus="H").R1_per_s,
                                  q.sel(nucleus="H").R1_per_s)
    for T, message in ((320, "was simulated"), (380, "outside the simulated range")):
        with pytest.raises(ValueError, match=message):
            p.at(temperature=T)
    with pytest.raises(ValueError, match="needs correction.master_curve"):
        nmrd(tmp_path, runs, "").run().at(temperature=330)


def test_with_measured_diffusion(tmp_path):
    runs = {T: liquid(T, -0.1, 100) for T in (300, 320)}
    p = nmrd(tmp_path, runs, "").run()
    q = p.with_diffusion({"liq": {300: 1.5 * D_self(300)}})                  # D' 1.5 times the simulated one
    tau, R1 = exact(300, D_scale=1.5)
    assert q.temperatures_K == [300.0]
    assert q.corrections().table()["tau/ps"][0] == pytest.approx(tau * 1e12, rel=2e-3)
    np.testing.assert_allclose(q.sel(nucleus="H").R1_per_s, R1, rtol=5e-3)
    for bad, message in (({"water": {300: 1e-10}}, "unknown residue water; valid: liq"),
                         ({"liq": 1e-10}, "give {residue: {T: D in m.2/s}}"),
                         ({"liq": {310: 1e-10}}, "no simulated temperature")):
        with pytest.raises(ValueError, match=message):
            p.with_diffusion(bad)


def test_master_curve_temperatures_must_be_converged(tmp_path):
    runs = {300: liquid(300, -0.1, 5), 320: liquid(320, -0.1, 100), 340: liquid(340, -0.1, 100)}
    with pytest.raises(NotConvergedError, match="300 K is in correction.master_curve"):
        nmrd(tmp_path, runs, "master_curve: [300, 320]").run()
    for master in ("[]", "[320]"):
        with pytest.raises(ValueError, match="two or more converged temperatures"):
            nmrd(tmp_path, runs, f"master_curve: {master}")


# ---- test system ---------------------------------------------------------------------------------------------------

MASTER = [298, 318, 338, 358]
PLATEAU = [338, 358]          # F-F misses the 2 % plateau check there on the 2023 tables (PLAN WP6); accepted


def system(root, temperatures, master, run_over=None):
    """NMRD of the test system (nvt_inter); with *run_over*, the first temperature cut to that many d^2/D'."""
    for T in temperatures:
        (root / f"{T}K").mkdir(parents=True)
        c = load(DATA / f"{T}K.npz")["nvt_inter"]
        if run_over and T == temperatures[0]:
            c = dataclasses.replace(c, run_s=run_over * max(_d2D(T).values()))
        save(root / f"{T}K" / "nmrd.npz", [c])
    accept = [T for T in PLATEAU if T in master]
    (root / "nmrd.yaml").write_text(
        "root: .\nsystem: test\nresidues: {cation: TEP, anion: NTF2}\npairs: [\"H-H\", \"F-F\", \"H-F\", \"F-H\"]\n"
        f"temperatures: {temperatures}\nruns: [nvt_inter]\nfields_MHz: {{min: 0.01, max: 400, n: 5}}\n"
        f"correction: {{intra: none, master_curve: {master}, accept_unconverged: {accept}}}\n")
    return NMRD(root / "nmrd.yaml").run()


_FULL = {}


def _d2D(T):
    return {p: d**2 * 1e-18 / (D * 1e-11) for p, d, D in zip(*(_full()[k][_full()["T/K"] == T]
                                                                for k in ("pair", "d/nm", "D'/1e-11 m2/s")))}


def _full():
    if not _FULL:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            _FULL.update(system(Path(tmp), MASTER, MASTER).corrections(contribution="inter").columns)
    return _FULL


@pytest.mark.skipif(not DATA.exists(), reason="test-system data absent")
def test_leave_one_out_on_the_test_system(tmp_path):
    full = _full()
    ref = {(T, p): (t, e) for T, p, t, e in zip(full["T/K"], full["pair"], full["tau/ps"], full["error/ps"])}
    print("\n  T  pair  tau_full/ps     master alone (own d, D')   own data to 5 d2/D' + master")
    worst = {"alone": 0, "cut": 0}
    for T in (298, 318, 338):
        others = [x for x in MASTER if x != T]
        p = system(tmp_path / f"{T}", [T] + others, others)
        c, diff = p._corrections, p._difference
        keys = list(zip(*(p.terms[k].tolist() for k in KEY)))
        curves = _master(keys, c["T/K"], diff["dg"], diff["master_K"])
        cut = system(tmp_path / f"{T}cut", [T] + others, others, run_over=5).corrections(temperature=T,
                                                                                      contribution="inter").table()
        for i in np.flatnonzero((c["T/K"] == T) & (c["contribution"] == "inter")):
            d, D = c["d/nm"][i] * 1e-9, c["D'/1e-11 m2/s"][i] * 1e-11
            r = dict(d=d, D=D, tau_model=4 / 9 * d**2 / D)
            _transfer(r, curves[keys[i]], diff["master_K"])
            pair = c["pair"][i]
            (tf, ef), k = ref[(T, pair)], list(cut["pair"]).index(pair)
            a, b = r["tau"] * 1e12 / tf - 1, cut["tau/ps"][k] / tf - 1
            worst = {"alone": max(worst["alone"], abs(a)), "cut": max(worst["cut"], abs(b))}
            print(f"{T}  {pair}  {tf:6.1f} +- {ef:3.1f}   {r['tau'] * 1e12:6.1f} +- {r['tau_err'] * 1e12:3.1f} {a:+6.1%}"
                  f"        {cut['tau/ps'][k]:6.1f} +- {cut['error/ps'][k]:3.1f} {b:+6.1%}")
    print("worst |deviation|:", {k: f"{v:.1%}" for k, v in worst.items()})
    # 3 % is the goal; H-F and F-H (the same normalised function) differ by 4.7 % at 298 K in the full runs themselves
    assert worst["cut"] < 0.04 and worst["alone"] < 0.06


@pytest.mark.skipif(not DATA.exists(), reason="test-system data absent")
def test_253_and_268K_from_the_master_curve(tmp_path):
    p = system(tmp_path, [253, 268, *MASTER], MASTER)
    k = p.corrections(contribution="inter")
    print("\n" + str(k.table()))
    low = np.isin(k.columns["T/K"], [253, 268])
    assert (k.columns["converged"][low] == "transferred").all() and (k.columns["error/ps"][low] > 0).all()
    for T in (253, 268):
        for nucleus in ("H", "F"):
            s = p.sel(nucleus=nucleus, temperature=T)
            assert np.isfinite(s.R1_per_s).all() and (s.R1_err_per_s > 0).all()
            print(f"{T} K {nucleus}: R1 = {s.R1_per_s[0]:.4g} +- {s.R1_err_per_s[0]:.2g} s^-1 at "
                  f"{p.field_MHz[0]:g} MHz, {s.R1_per_s[-1]:.4g} +- {s.R1_err_per_s[-1]:.2g} at {p.field_MHz[-1]:g} MHz")
    q = p.at(temperature=308)
    assert q.temperatures_K == [308.0] and np.isfinite(q.sel(nucleus="H").R1_per_s).all()
