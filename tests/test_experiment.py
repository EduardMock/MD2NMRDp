"""FFC data, comparison, figure and diffusion from the low-field slope (PLAN.md WP10).

The check of the test system (simulated and measured 1H profile at 283 K in one figure, tests/output/wp10_283K.png)
skips without data. Run with -s to see the numbers: sbatch --wait scripts/pytest.sbatch tests/test_experiment.py -s
"""
from pathlib import Path

import numpy as np
import pytest

from md2nmrdp import FFC
from md2nmrdp.constants import GAMMA_RAD_S_T
from test_profile import DP, inter_all, nmrd

DATA = Path(__file__).parent / "data" / "p222h_ntf2"
MEASURED = Path("/data_2/ptc/emock/projects/4_phosphor_alkyl_il/Messdaten/ffc_data/overbeck/p222h_ntf2")
HEADER = "STELAR Export File\n\n_BRLX______\t_T1________\t_R1________\t____%err___\t+-err(R1)__\tZone\tFile\n\n"


def write_sef(path, field_MHz, R1, sdf=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(f" {f:.12e}\t {1 / r:.12e}\t {r:.12e}\t 1.0\t {0.01 * r:.6e}\t {i}\t {sdf}\n"
                                     for i, (f, r) in enumerate(zip(field_MHz, R1))))


def write_sdf(path, nucleus="19F", temp_C=25, bacq_MHz=None):
    gamma = GAMMA_RAD_S_T[nucleus[-1]]
    path.parent.mkdir(parents=True, exist_ok=True)
    bacq = gamma * 0.38 / (2 * np.pi * 1e6) if bacq_MHz is None else bacq_MHz
    path.write_text(f"STELAR Data File\n\nZONE=\t1\nTEMP=\t{temp_C}\nNUC =\t{nucleus}\nB0  =\t0.38\nBACQ=\t{bacq}\n"
                    "DATA=\t0\n1\t2\t3\t4\nZONE=\t2\nTEMP=\t99\n")


def test_nucleus_and_temperature_from_the_sdf_or_the_names(tmp_path):
    write_sdf(tmp_path / "a" / "raw.sdf")
    write_sef(tmp_path / "a" / "sample.sef", [1.0, 2.0], [3.0, 2.0], sdf="raw.sdf")
    write_sef(tmp_path / "b" / "liq_1H_298.sef", [1.0], [3.0])
    write_sef(tmp_path / "c" / "310K" / "liq_31P.sef", [1.0], [3.0])
    a, b, c = (FFC.load(p) for p in (tmp_path / "a", tmp_path / "b" / "liq_1H_298.sef",
                                     tmp_path / "c" / "310K" / "liq_31P.sef"))
    assert a.nucleus.tolist() == ["F", "F"] and np.allclose(a.temperature_K, 298.15)
    np.testing.assert_allclose([a.R1_per_s, a.R1_err_per_s], [[3, 2], [0.03, 0.02]])
    assert (b.nucleus[0], b.temperature_K[0], c.nucleus[0], c.temperature_K[0]) == ("H", 298, "P", 310)
    print(a, b, c, sep="\n")


def test_what_ffc_load_refuses(tmp_path):
    write_sef(tmp_path / "liq.sef", [1.0], [3.0])
    with pytest.raises(ValueError, match="1H, 19F, 31P"):
        FFC.load(tmp_path / "liq.sef")
    write_sdf(tmp_path / "raw" / "x.sdf")
    with pytest.raises(ValueError, match="raw decays"):
        FFC.load(tmp_path / "raw")
    write_sdf(tmp_path / "raw" / "x.sdf", nucleus="19F", bacq_MHz=16.3)          # BRLX in 1H MHz, not 19F MHz
    write_sef(tmp_path / "raw" / "y_19F_298.sef", [1.0], [3.0], sdf="x.sdf")
    with pytest.raises(ValueError, match="not in MHz of F"):
        FFC.load(tmp_path / "raw")


def test_compare_finds_the_scaling_factor_and_plot_draws_one_axis_per_nucleus(tmp_path):
    profile = nmrd(tmp_path, [inter_all()[0]]).run()
    f, R1 = profile.field_MHz[3:25:3], profile.sel(nucleus="H", temperature=300).R1_per_s[3:25:3]
    write_sef(tmp_path / "ffc" / "liq_1H_300.sef", f, 1.25 * R1)
    write_sef(tmp_path / "ffc" / "liq_1H_250.sef", f, R1)                          # no simulated temperature
    ffc = FFC.load(tmp_path / "ffc")
    cmp = profile.compare(ffc)
    print(cmp, cmp.residuals, sep="\n")
    np.testing.assert_allclose(cmp.scaling["scaling"], [1.25], rtol=1e-9)
    np.testing.assert_allclose(cmp.scaling["rms/%"], [25], rtol=1e-9)
    assert cmp.scaling["rms scaled/%"][0] < 1e-6 and len(cmp.residuals["field/MHz"]) == len(f)
    fig = profile.plot(experiment=ffc)
    assert len(fig.axes) == 1 and "MHz" in fig.axes[0].get_xlabel() and "H" in fig.axes[0].get_xlabel()
    with pytest.raises(ValueError, match="no measured field"):
        profile.compare(FFC.load(tmp_path / "ffc" / "liq_1H_250.sef"))


def test_diffusion_from_the_low_field_slope_of_the_model(tmp_path):
    table = nmrd(tmp_path, [inter_all()[0]]).run().diffusion()
    print(table)
    np.testing.assert_allclose(table["D'_MSD/1e-11 m2/s"], DP * 1e11)
    np.testing.assert_allclose(table["ratio"], 1, rtol=0.05)


@pytest.mark.skipif(not (DATA / "283K.npz").exists() or not MEASURED.exists(), reason="test-system data absent")
def test_check_figure_of_the_test_system_at_283K(tmp_path):
    from test_p222h_ntf2 import nmrd as test_system

    temperatures = [283, 298, 318, 338, 358]
    profile = test_system(tmp_path, temperatures, ["nvt_inter"], accept=temperatures).run()   # 283 K not converged
    ffc = FFC.load(MEASURED)
    cmp = profile.compare(ffc)
    print(f"\n{ffc}\n{cmp}\n{cmp.residuals}\n{profile.diffusion()}")
    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    profile.sel(nucleus="H", temperature=283).plot(experiment=ffc).savefig(out / "wp10_283K.png", dpi=150)
    assert cmp.scaling["T/K"].tolist() == [283] and 0.3 < cmp.scaling["scaling"][0] < 3
