"""NMRD and Profile: known G(t) in, known J and R1 out; groups, checks, save/load, compute (PLAN.md WP6)."""
import functools
import os

import numpy as np
import pytest

from md2nmrdp import NMRD, Profile
from md2nmrdp import hwang_freed as hf
from md2nmrdp.constants import GAMMA_RAD_S_T
from md2nmrdp.correlation import Correlations, load, save
from md2nmrdp.profile import BoxMismatchError, GroupError, NotConvergedError, RunGapError
from md2nmrdp.spectral import kww, kww_spectral_density, relaxation_rate

L_M, D_SELF, R_M = 5e-9, 1e-10, 1.5e-9          # box, self-diffusion of the liquid, cut-off of followed pairs
DP = 2 * D_SELF                                 # D' of like molecules
SPINS = {"A": 1000, "B": 2000}                  # two H groups of one residue, spins in the box
RHO = {g: n / L_M**3 for g, n in SPINS.items()}
T_S = np.r_[0, np.geomspace(1e-13, 26e-9, 230)]
N_FIELDS = 30


@functools.cache
def followed(d_m):
    """Exact Hwang-Freed G^n of pairs that start inside R_M, on T_S."""
    return hf.correlation(DP * T_S / d_m**2, start_radius=R_M / d_m)


def g0(partner, d_m):
    return 4 * np.pi * RHO[partner] / (3 * d_m**3)


def row(observed, partner, contribution, g, g0_m6, d_m=None, rho=np.nan, r_max=np.nan):
    """One row: g (time,) becomes two blocks g (1 +- 1 %), mean g."""
    return dict(observed=observed, partner=partner, contribution=contribution, g=np.stack([g * 1.01, g * 0.99]),
                g0=np.full(2, g0_m6), rho=rho, r_max=r_max)


def correlations(rows, run="nvt", box_m=L_M, run_s=100e-9, estimator="followed", t_s=T_S):
    n = len(rows)
    return Correlations(
        run=run, temperature_K=300.0, estimator=estimator, box_m=np.full(3, box_m), run_s=run_s, t_s=t_s,
        g_m6=np.stack([r["g"] for r in rows]), g0_m6=np.stack([r["g0"] for r in rows]),
        observed=np.array([r["observed"] for r in rows]), partner=np.array([r["partner"] for r in rows]),
        observed_residue=np.full(n, "liq"), partner_residue=np.full(n, "liq"),
        contribution=np.array([r["contribution"] for r in rows]), nuclei=np.full(n, "H-H"),
        partner_density_m3=np.array([r["rho"] for r in rows]), r_max_m=np.array([r["r_max"] for r in rows]),
        groups=np.array(list(SPINS)), group_residue=np.full(2, "liq"), group_nucleus=np.full(2, "H"),
        group_spins=np.array(list(SPINS.values())), residues=np.array(["liq"]), diffusion_m2_s=np.array([[D_SELF]]),
        msd_t_s=np.zeros(0), msd_m2=np.zeros((1, 1, 0)), provenance="synthetic")


def nmrd(tmp_path, runs, correction="intra: none"):
    (tmp_path / "300K").mkdir(exist_ok=True)
    save(tmp_path / "300K" / "nmrd.npz", runs)
    (tmp_path / "nmrd.yaml").write_text(
        f"root: .\nsystem: synthetic\nresidues: {{liq: LIQ}}\npairs: [\"H-H\"]\ntemperatures: [300]\n"
        f"runs: [{', '.join(r.run for r in runs)}]\nfields_MHz: {{min: 0.01, max: 400, n: {N_FIELDS}}}\n"
        f"correction: {{{correction}}}\n")
    return NMRD(tmp_path / "nmrd.yaml")


def rate(J):
    field_T = 2 * np.pi * np.geomspace(0.01, 400, N_FIELDS) * 1e6 / GAMMA_RAD_S_T["H"]
    return relaxation_rate(J, "H", "H", field_T)


def hwang_freed_rate(G0, d_m):
    return rate(lambda w: G0 * d_m**2 / DP * hf.spectral_density(w * d_m**2 / DP))


def inter_all(d_m=0.3e-9, **kw):
    """One unresolved inter row whose G(t) is the exact followed Hwang-Freed function."""
    G0 = 4 * np.pi * (RHO["A"] + RHO["B"]) / (3 * d_m**3)
    return correlations([row("all", "all", "inter", G0 * followed(d_m), G0, rho=RHO["A"] + RHO["B"], r_max=R_M)], **kw), G0


def test_followed_hwang_freed_data_give_the_model(tmp_path):
    c, G0 = inter_all()
    p = nmrd(tmp_path, [c]).run()
    np.testing.assert_allclose(p.sel(nucleus="H", temperature=300).R1_per_s, hwang_freed_rate(G0, 0.3e-9), rtol=1e-3)
    k = p.corrections().table()
    assert k["d/nm"][0] == pytest.approx(0.3, rel=1e-9) and k["D'/1e-11 m2/s"][0] == pytest.approx(20)
    assert k["tau/ps"][0] == pytest.approx(4 / 9 * 0.09e-18 / DP * 1e12, rel=1e-3) and k["converged"][0] == "yes"
    assert np.isnan(k["t_tr/ns"][0]) and k["t_max/ns"][0] == pytest.approx(25, rel=6e-2)
    assert (p.sel(nucleus="H", temperature=300).R1_err_per_s > 0).all()


def test_minimum_image_data_with_the_box_factor_give_the_model(tmp_path):
    d = 0.3e-9
    G0 = g0("A", d) + g0("B", d)
    t_tr = hf.trusted_time_s(L_M, DP)
    u = DP * T_S / d**2
    g = np.zeros_like(T_S)
    ok = T_S <= 1.05 * t_tr
    g[ok] = G0 * hf.correlation(u[ok]) / hf.box_factor(u[ok], L_M / (2 * d))
    tail = 4 * np.pi * (RHO["A"] + RHO["B"]) / (3 * (L_M / 2) ** 3)
    c = correlations([row("all", "all", "inter", g, G0 - tail, rho=RHO["A"] + RHO["B"])], estimator="minimum-image")
    p = nmrd(tmp_path, [c]).run()
    np.testing.assert_allclose(p.sel(nucleus="H", temperature=300).R1_per_s, hwang_freed_rate(G0, d), rtol=2e-3)
    k = p.corrections().table()
    assert k["t_tr/ns"][0] == pytest.approx(t_tr * 1e9) and k["t_max/ns"][0] == pytest.approx(t_tr * 1e9, rel=6e-2)
    assert k["f_ecc"][0] == pytest.approx(1, abs=2e-3)


def test_kww_intra_data_give_the_kww_spectral_density(tmp_path):
    G0 = 3e59
    c = correlations([row("A", "B", "intra", G0 * kww(T_S, 1.0, 5e-12, 0.6), G0)])
    p = nmrd(tmp_path, [c], "intra: kww, kww_fit_ps: {H-H: [0.5, 50]}").run()
    expected = rate(lambda w: G0 * kww_spectral_density(w, 1.0, 5e-12, 0.6))
    np.testing.assert_allclose(p.sel(group="A", temperature=300).R1_per_s, expected, rtol=1e-3)
    np.testing.assert_allclose(p.sel(nucleus="H", temperature=300).R1_per_s, expected / 3, rtol=1e-3)   # 1 of 3 H
    k = p.corrections().table()
    assert (k["A"][0], k["tau_K/ps"][0], k["beta"][0]) == pytest.approx((1.0, 5.0, 0.6), rel=1e-3)
    with pytest.raises(ValueError, match="no fit window for H-H"):
        nmrd(tmp_path, [c], "intra: kww").run()


def grouped():
    """Inter rows of the four group pairs (different d), and the same liquid as one unresolved row."""
    d = {("A", "A"): 0.35e-9, ("A", "B"): 0.30e-9, ("B", "A"): 0.30e-9, ("B", "B"): 0.28e-9}
    rows, total, total0 = [], 0, 0
    for (a, b), d_ab in d.items():
        G0 = g0(b, d_ab)
        rows.append(row(a, b, "inter", G0 * followed(d_ab), G0, rho=RHO[b], r_max=R_M))
        total, total0 = total + SPINS[a] / 3000 * G0 * followed(d_ab), total0 + SPINS[a] / 3000 * G0
    one = row("all", "all", "inter", total, total0, rho=RHO["A"] + RHO["B"], r_max=R_M)
    return correlations(rows), correlations([one])


def test_group_shares_add_up_and_the_rate_does_not_depend_on_the_grouping(tmp_path):
    with_groups, without = grouped()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    h = nmrd(tmp_path / "a", [with_groups]).run().sel(nucleus="H", temperature=300)
    h0 = nmrd(tmp_path / "b", [without]).run().sel(nucleus="H", temperature=300)
    np.testing.assert_allclose(h.R1_per_s, h0.R1_per_s, rtol=5e-3)
    for split, parts in (("group", ["A", "B"]), ("partner", ["A", "B"]), ("contribution", ["inter"])):
        t = h.table(split=split)
        np.testing.assert_allclose(sum(t[x] for x in parts), t["total"], rtol=1e-12)
    np.testing.assert_allclose(h.sel(group="A").R1_per_s / 3 + 2 * h.sel(group="B").R1_per_s / 3, h.R1_per_s, rtol=1e-12)
    np.testing.assert_allclose(h.table(split="group")["A"], h.sel(group="A").R1_per_s / 3, rtol=1e-12)
    with pytest.raises(GroupError, match="not resolved by group"):
        h0.table(split="group")
    with pytest.raises(GroupError, match="inter terms are not resolved by partner"):
        h0.sel(partner="B")


def test_wrong_strings_are_refused_with_the_valid_ones(tmp_path):
    p = nmrd(tmp_path, [inter_all()[0]]).run()
    with pytest.raises(ValueError, match="valid are H"):
        p.sel(nucleus="F")
    with pytest.raises(ValueError, match="valid are contribution, pair, group, partner"):
        p.sel(nucleus="H", temperature=300).table(split="groups")
    with pytest.raises(ValueError, match="unknown colour"):
        p.sel(colour="red")
    with pytest.raises(ValueError, match="valid are 300"):
        p.sel(temperature=298)


def test_runs_in_different_boxes_are_refused(tmp_path):
    a, b = inter_all(run="a")[0], inter_all(run="b", box_m=L_M * 1.001)[0]
    with pytest.raises(BoxMismatchError, match="'a' .* and 'b' .* differ by 0.10 %"):
        nmrd(tmp_path, [a, b]).run()


def test_runs_are_stitched_and_a_gap_is_refused(tmp_path):
    fine, G0 = inter_all(run="fine", run_s=8e-9)                              # used up to 2 ns
    coarse = inter_all(run="coarse")[0]
    p = nmrd(tmp_path, [fine, coarse]).run()
    np.testing.assert_allclose(p.sel(nucleus="H", temperature=300).R1_per_s, hwang_freed_rate(G0, 0.3e-9), rtol=1e-3)
    assert "fine 0 to" in p.provenance and "coarse 2000 to" in p.provenance
    gap = np.r_[0, np.geomspace(3e-9, 26e-9, 50)]
    coarse = correlations([dict(row("all", "all", "inter", np.interp(gap, T_S, fine.g_m6[0, 0]), G0,
                                    rho=RHO["A"] + RHO["B"], r_max=R_M))], run="coarse", t_s=gap)
    with pytest.raises(RunGapError, match="no data between 2000 ps"):
        nmrd(tmp_path, [fine, coarse]).run()


def test_unconverged_runs_raise_unless_accepted(tmp_path):
    short, _ = inter_all(run_s=5e-9)                                          # 11 times d2/D'
    with pytest.raises(NotConvergedError, match="covers 11 times d2/D' .needed: 20"):
        nmrd(tmp_path, [short]).run()
    p = nmrd(tmp_path, [short], "intra: none, accept_unconverged: [300]").run()
    assert p.corrections().table()["converged"][0] == "accepted" and "NOT CONVERGED" in p.provenance
    drift, G0 = inter_all()
    drift.g_m6[:] += 0.02 * G0 * np.exp(-T_S / 50e-9)                         # a difference that keeps growing
    with pytest.raises(NotConvergedError, match="changes by .* % of tau"):
        nmrd(tmp_path, [drift]).run()


def test_profile_round_trip_and_tables_print(tmp_path):
    p = nmrd(tmp_path, [grouped()[0]]).run()
    p.save(tmp_path / "results")
    q = Profile.load(tmp_path / "results")
    h, h1 = p.sel(nucleus="H", temperature=300), q.sel(nucleus="H", temperature=300)
    np.testing.assert_array_equal(h.R1_per_s, h1.R1_per_s)
    np.testing.assert_array_equal(h.R1_err_per_s, h1.R1_err_per_s)
    assert q.provenance == p.provenance and q.nuclei == ["H"] and q.temperatures_K == [300.0]
    assert str(q.corrections(pair="H-H").table()) == str(p.corrections(pair="H-H").table())
    assert "field/MHz" in str(h1.table(split="group")) and "tau/ps" in str(q.corrections().table())


def test_compute_writes_the_file_of_one_temperature(tmp_path):
    import MDAnalysis as mda
    from MDAnalysis.coordinates.memory import MemoryReader

    rng = np.random.default_rng(1)
    n, frames, box, step = 30, 200, 20.0, 0.3                  # molecules of each kind, frames of 1 ps, Å
    resindex = np.r_[np.repeat(np.arange(n), 2), n + np.arange(n)]
    u = mda.Universe.empty(3 * n, 2 * n, atom_resindex=resindex, trajectory=True)
    u.add_TopologyAttr("names", ["H1", "H2"] * n + ["F1"] * n)
    u.add_TopologyAttr("elements", ["H", "H"] * n + ["F"] * n)
    u.add_TopologyAttr("resnames", ["MOL"] * n + ["ION"] * n)
    u.add_TopologyAttr("resids", np.arange(1, 2 * n + 1))
    centres = rng.uniform(0, box, (2 * n, 3)) + np.cumsum(rng.normal(0, step, (frames, 2 * n, 3)), 0)
    x = centres[:, resindex]
    x[:, 1:2 * n:2, 0] += 1.0                                  # rigid H-H, 1 Å, no rotation
    u.load_new(np.mod(x, box).astype(np.float32), format=MemoryReader, dimensions=[box] * 3 + [90] * 3, dt=1.0)
    root = tmp_path / "data"
    (root / "300K" / "nvt").mkdir(parents=True)
    u.atoms.write(str(root / "top.pdb"))
    with mda.Writer(str(root / "300K" / "nvt" / "traj.dcd"), u.atoms.n_atoms) as w:
        for _ in u.trajectory:
            w.write(u.atoms)
    (tmp_path / "nmrd.yaml").write_text(
        "root: data\nsystem: walkers\nresidues: {mol: MOL, ion: ION}\npairs: [\"H-H\", \"H-F\", \"F-H\"]\n"
        "temperatures: [300]\nruns: [nvt]\ngroups: {mol: {H: \"H*\"}, ion: {F: \"F*\"}}\n"
        "correction: {intra: none, msd_fit_ns: [0.005, 0.04], accept_unconverged: [300]}\n")
    nmrd = NMRD(tmp_path / "nmrd.yaml")
    assert str(nmrd.groups()).split("\n")[1].split() == ["mol", "H", "H", "2", "H1", "H2"]

    path = nmrd.compute(task=0)
    assert path == root / "300K" / "nmrd.npz"
    c = load(path)["nvt"]
    rows = {(o, p, k): i for i, (o, p, k) in enumerate(zip(c.observed, c.partner, c.contribution))}
    assert set(rows) == {("H", "H", "intra"), ("H", "H", "inter"), ("H", "F", "inter"), ("F", "H", "inter")}
    intra = c.g_m6[rows["H", "H", "intra"]]
    np.testing.assert_allclose(intra[np.isfinite(intra)], 1e60, rtol=1e-4)       # 1/r^6 of 1 Å, constant
    np.testing.assert_allclose(c.g_m6[rows["F", "H", "inter"]], 2 * c.g_m6[rows["H", "F", "inter"]])
    assert c.diffusion_m2_s.mean(1) == pytest.approx(step**2 / 2 * 1e-8, rel=0.3)   # sigma^2 / (2 dt), m2/s
    p = nmrd.run()
    assert np.isfinite(p.sel(nucleus="H", temperature=300).R1_per_s).all()
    assert set(p.corrections().table()["converged"]) <= {"yes", "accepted", "-"}


def test_parallel_correlator_equals_the_serial_call(tmp_path):
    from md2nmrdp import trajectory
    from md2nmrdp.profile import _correlate

    assert len(os.sched_getaffinity(0)) >= 2                    # pytest.sbatch gives 4 CPUs
    rng = np.random.default_rng(2)
    frames, atoms, box = 150, 40, np.full(3, 12.0)
    x = (rng.uniform(0, 12, (atoms, 3)) + np.cumsum(rng.normal(0, 0.3, (frames, atoms, 3)), 0)).astype(np.float32)
    residue = np.arange(atoms) // 2
    path = tmp_path / "positions.npy"
    np.save(path, x)
    np.savez(path.with_suffix(".npz"), box_A=box, residue=residue)
    lags, origins = np.array([0, 1, 5, 20]), np.arange(140)        # late origins miss the last lag
    jobs = {"inter": (np.arange(20), np.arange(20, 40), [3.0, 6.0]), "like": (np.arange(20), np.arange(20), 6.0),
            "intra": (np.arange(40), np.arange(40), None)}
    out = _correlate(path, jobs, lags, origins)
    for k, (i, j, r_max) in jobs.items():
        ref = trajectory.dipolar_correlation(x, box, i, j, lags, origins, r_max, same_molecule=residue)["g_A6"]
        np.testing.assert_allclose(out[k]["g_A6"], ref, rtol=1e-9, atol=1e-12 * np.nanmax(abs(ref)))


def test_a_run_too_short_for_the_msd_window_raises_before_the_correlator(tmp_path, monkeypatch):
    import MDAnalysis as mda
    from MDAnalysis.coordinates.memory import MemoryReader

    from md2nmrdp import profile

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(profile, "_correlate", lambda *a: pytest.fail("the correlator ran"))
    u = mda.Universe.empty(4, 2, atom_resindex=[0, 0, 1, 1], trajectory=True)
    u.add_TopologyAttr("names", ["H1", "H2"] * 2)
    u.add_TopologyAttr("resnames", ["MOL"] * 2)
    u.add_TopologyAttr("masses", [1.0] * 4)
    u.load_new(np.random.default_rng(3).uniform(0, 10, (50, 4, 3)).astype(np.float32), format=MemoryReader,
               dimensions=[10.0] * 3 + [90] * 3, dt=1.0)
    config = {"residues": {"mol": "MOL"}, "pairs": ["H-H"], "correction": {"msd_fit_ns": [1, 10]}}
    with pytest.raises(ValueError, match="no two MSD lags"):
        profile._trajectory_stage(u, {"H": ("mol", "H", ["H1", "H2"])}, ["mol"], config, "nvt", 300)
