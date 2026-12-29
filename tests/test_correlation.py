"""File of one temperature: round trip, SI conversion, 2023 tables, refusals (PLAN.md WP5)."""
import dataclasses
import time
from pathlib import Path

import numpy as np
import pytest

from md2nmrdp.correlation import PER_DECADE, _log_bins, from_trajectory, load, read_tables, save

GROUPS = {"CH3": ("cation", "H", ("HC1", "HC2", "HC3")), "PH": ("cation", "H", ("HP1",)),
          "P": ("cation", "P", ("P31",)), "CF3": ("anion", "F", ("F1", "F2", "F3"))}
MOLECULES = {"cation": 4, "anion": 4}
REAL = Path(__file__).parent / "data" / "p222h_ntf2" / "298K.npz"


def trajectory_result():
    """Correlations from hand-made trajectory-stage dicts (Å, frames)."""
    lags = np.array([0, 1, 3])
    g_inter = np.zeros((2, 10, 3))
    g_inter[0], g_inter[1] = 0.1, 0.2                         # two shells, Å^-6
    rows = {("CH3", "CF3", "inter"): dict(lags=lags, g_A6=g_inter, r_edges_A=np.array([0.0, 2.0, 4.0]),
                                          n_observed=12, partner_density_A3=0.01),
            ("CH3", "CH3", "intra"): dict(lags=lags, g_A6=np.full((1, 10, 3), 0.05), r_edges_A=np.array([0.0, np.inf]),
                                          n_observed=12, partner_density_A3=0.01)}
    msd_lags = np.array([0, 1000, 2000, 4000])                # 0.5 ps frames: 0, 0.5, 1, 2 ns
    msd_A2 = np.tile(6 * 2e-9 * msd_lags * 0.5e-12 * 1e20, (10, 1))
    msd = {"anion": dict(lags=msd_lags, msd_A2=msd_A2), "cation": dict(lags=msd_lags, msd_A2=2 * msd_A2)}
    meta = {"box_A": np.array([10.0, 10.0, 10.0]), "dt_ps": 0.5, "com_A": np.zeros((100, 8, 3))}
    return from_trajectory(rows, msd, meta, GROUPS, MOLECULES, run="nvt", temperature_K=298)


def test_trajectory_results_are_converted_to_si():
    c = trajectory_result()
    np.testing.assert_allclose(c.t_s, [0, 0.5e-12, 1.5e-12])
    np.testing.assert_allclose(c.g_m6[0], 0.3e60)
    np.testing.assert_allclose(c.g_m6[1], 0.05e60)
    np.testing.assert_allclose(c.g0_m6[0], (0.3 + 4 * np.pi * 0.01 / (3 * 4.0 ** 3)) * 1e60)
    np.testing.assert_allclose(c.g0_m6[1], 0.05e60)
    np.testing.assert_allclose(c.partner_density_m3, [0.01e30, np.nan])
    np.testing.assert_allclose(c.r_max_m, [4e-10, np.inf])
    np.testing.assert_allclose(c.box_m, 1e-9)
    assert c.run_s == pytest.approx(5e-11)
    np.testing.assert_allclose(c.diffusion_m2_s, [[4e-9] * 10, [2e-9] * 10], rtol=1e-9)   # cation, anion
    assert list(c.nuclei) == ["H-F", "H-H"] and list(c.observed_residue) == ["cation", "cation"]
    assert list(c.partner_residue) == ["anion", "cation"] and list(c.contribution) == ["inter", "intra"]
    assert dict(zip(c.groups, c.group_spins)) == {"CH3": 12, "PH": 4, "P": 4, "CF3": 12}
    assert c.estimator == "followed"


def test_round_trip_keeps_every_field(tmp_path):
    a = trajectory_result()
    b = dataclasses.replace(a, run="nvt_long", g_m6=2 * a.g_m6)
    save(tmp_path / "298K.npz", [a, b])
    runs = load(tmp_path / "298K.npz")
    assert list(runs) == ["nvt", "nvt_long"]
    for old, new in zip((a, b), runs.values()):
        for f in dataclasses.fields(old):
            x, y = getattr(old, f.name), getattr(new, f.name)
            if isinstance(x, np.ndarray):
                np.testing.assert_array_equal(x, y)
            else:
                assert x == y and type(x) is type(y), f.name


def write(path, t_ps, g):
    np.savetxt(path, np.c_[t_ps, g], fmt="%.10G")


def tables(tmp_path, n=3000):
    t = np.arange(n) * 0.2
    write(tmp_path / "inter_HF_catani_1_major.dat", t, 0.010 * np.exp(-t / 50))
    write(tmp_path / "inter_HF_catani_5_major.dat", t, 0.012 * np.exp(-t / 50))
    write(tmp_path / "inter_HH_catcat_1_major.dat", t, 0.020 * np.exp(-t / 50))
    write(tmp_path / "intra_HH_cat_HC1_total.dat", t, 0.75 * 0.04 * np.exp(-t / 10))     # CH3: 3 of 4 H
    write(tmp_path / "intra_HP_cat_HC1_total.dat", t, 0.75 * 0.01 * np.exp(-t / 10))
    write(tmp_path / "inter_HH_1.dat", t, t)                                                # older name: ignored
    (tmp_path / "ddrelax_inter.out").write_text("log")
    return t


def read(directory):
    return read_tables(directory, GROUPS, MOLECULES, run="nvt_inter", temperature_K=298, box_m=2e-9,
                       run_s=1e-9, diffusion_m2_s={"cation": 4e-11})


def test_tables_are_read_by_name_and_divided_by_the_group_fraction(tmp_path):
    tables(tmp_path)
    c = read(tmp_path)
    assert c.estimator == "minimum-image"
    rows = list(zip(c.observed, c.partner, c.contribution, c.nuclei))
    assert rows == [("all", "all", "inter", "H-F"), ("all", "all", "inter", "H-H"),
                    ("CH3", "all", "intra", "H-H"), ("CH3", "P", "intra", "H-P")]
    assert c.g_m6.shape[:2] == (4, 2)
    np.testing.assert_allclose(c.g0_m6[:, 0], [0.010e60, 0.020e60, 0.04e60, 0.01e60])
    np.testing.assert_allclose(c.g0_m6[0, 1], 0.012e60)
    assert np.isnan(c.g_m6[1:, 1]).all()                                     # one block only
    np.testing.assert_allclose(c.t_s[:50], np.arange(50) * 0.2e-12)          # early points kept
    np.testing.assert_allclose(c.g_m6[2, 0], 0.04e60 * np.exp(-c.t_s / 10e-12), rtol=5e-3)   # bin mean of a curve
    np.testing.assert_allclose(c.partner_density_m3[:2], [12 / 8e-27, 12 / 8e-27])   # 3 F x 4 anions; 4 H x 3 other cations
    assert np.isnan(c.partner_density_m3[2:]).all() and np.isnan(c.r_max_m).all()
    np.testing.assert_allclose(c.diffusion_m2_s, [[4e-11], [np.nan]])


def test_log_bins_keep_a_straight_line_and_thin_the_grid():
    t = np.arange(250_000) * 0.2
    tb, gb = _log_bins(t, np.stack([3 * t + 1, -t]))
    np.testing.assert_allclose(gb, np.stack([3 * tb + 1, -tb]))
    np.testing.assert_array_equal(tb[:80], t[:80])
    assert len(tb) < PER_DECADE * np.log10(len(t))


def test_tables_refuse_what_cannot_be_read(tmp_path):
    with pytest.raises(ValueError, match="no G2 tables"):
        read(tmp_path)
    t = tables(tmp_path)
    write(tmp_path / "intra_HH_cat_HZ9_total.dat", t, t)
    with pytest.raises(ValueError, match="atom HZ9 is in no H group"):
        read(tmp_path)
    (tmp_path / "intra_HH_cat_HZ9_total.dat").unlink()
    write(tmp_path / "inter_FF_xyzxyz_1_major.dat", t, t)
    with pytest.raises(ValueError, match="residue 'xyz' is not one of cat, ani"):
        read(tmp_path)
    (tmp_path / "inter_FF_xyzxyz_1_major.dat").unlink()
    write(tmp_path / "inter_FF_aniani_1_major.dat", t / 2, t)
    with pytest.raises(ValueError, match="time axis differs"):
        read(tmp_path)


@pytest.mark.skipif(not REAL.exists(), reason="converted test system absent (tests/convert_p222h_ntf2.sbatch)")
def test_converted_test_system_loads_in_under_a_second():
    start = time.perf_counter()
    runs = load(REAL)
    assert time.perf_counter() - start < 1.0
    c = runs["nvt_inter"]
    assert c.estimator == "minimum-image" and c.temperature_K == 298
    inter = c.contribution == "inter"
    assert (c.observed[inter] == "all").all() and np.isfinite(c.g0_m6[:, 0]).all()
    assert dict(zip(c.groups, c.group_spins)) == {"PH": 512, "CH2": 3072, "CH3": 4608, "P": 512, "CF3": 3072}
