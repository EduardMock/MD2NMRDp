"""NMRD.plan: run length, frame spacing and box per temperature, from the files, the headers or the estimates (WP9).

Run with -s to see the table of the test system: sbatch --wait scripts/pytest.sbatch tests/test_plan.py -s
"""
from pathlib import Path

import numpy as np
import pytest

from md2nmrdp import NMRD
from md2nmrdp.correlation import save
from test_profile import inter_all

DATA = Path(__file__).parent / "data" / "p222h_ntf2"


def write_trajectory(root, folder, frames=10, dt_ps=2.0, box_A=30.0):
    """Topology in *root*, a trajectory of *frames* frames in *folder*."""
    import MDAnalysis as mda
    from MDAnalysis.coordinates.memory import MemoryReader

    u = mda.Universe.empty(2, 1, atom_resindex=[0, 0], trajectory=True)
    u.add_TopologyAttr("names", ["H1", "H2"])
    u.add_TopologyAttr("resnames", ["LIQ"])
    u.add_TopologyAttr("resids", [1])
    x = np.random.default_rng(0).uniform(0, box_A, (frames, 2, 3)).astype(np.float32)
    u.load_new(x, format=MemoryReader, dimensions=[box_A] * 3 + [90] * 3, dt=dt_ps)
    u.atoms.write(str(root / "top.gro"))
    folder.mkdir(parents=True)
    with mda.Writer(str(folder / "traj.xtc"), 2) as w:
        for _ in u.trajectory:
            w.write(u.atoms)


def test_plan_reads_files_headers_and_estimates(tmp_path):
    # d = 0.3 nm, D' = 2e-10 m2/s: d2/D' = 0.45 ns, run needed 45 to 112.5 ns, refused below 9 ns
    for T, run_ns in ((300, 100), (310, 30), (320, 5)):
        (tmp_path / f"{T}K").mkdir()
        save(tmp_path / f"{T}K" / "nmrd.npz", [inter_all(run_s=run_ns * 1e-9)[0]])
    write_trajectory(tmp_path, tmp_path / "330K" / "nvt")
    (tmp_path / "nmrd.yaml").write_text(
        "root: .\nsystem: synthetic\nresidues: {liq: LIQ}\npairs: [\"H-H\"]\ntemperatures: [300, 310, 320, 330, 340]\n"
        "runs: [nvt]\nestimates: {d_nm: 0.3, D_inter_m2_s: {330: 2e-10}}\n")
    table = NMRD(tmp_path / "nmrd.yaml").plan()
    print(table)
    assert table["status"] == ["ok", "short by 33 %", "use master_curve", "use master_curve",
                               "give estimates.D_inter_m2_s at 340 K"]
    np.testing.assert_allclose(table["d2/D' / ns"][:4], 0.45, rtol=1e-6)
    assert table["run needed / ns"][0] == "45 to 110"
    np.testing.assert_allclose(table["run found / ns"][:4], [100, 30, 5, 0.02], rtol=1e-4)
    np.testing.assert_allclose(table["frames every / ps"][:4], [0.1, 0.1, 0.1, 2.0], rtol=1e-4)
    np.testing.assert_allclose(table["box / nm"][:4], [5, 5, 5, 3], rtol=1e-4)
    assert np.isnan(table["run found / ns"][4]) and table["run needed / ns"][4] == "-"


@pytest.mark.skipif(not DATA.exists(), reason="test-system data absent")
def test_plan_of_the_test_system(tmp_path):
    temperatures = sorted(int(p.stem[:-1]) for p in DATA.glob("*K.npz"))
    for T in temperatures:
        (tmp_path / f"{T}K").mkdir()
        (tmp_path / f"{T}K" / "nmrd.npz").symlink_to(DATA / f"{T}K.npz")
    (tmp_path / "nmrd.yaml").write_text(
        "root: .\nsystem: test\nresidues: {cation: TEP, anion: NTF2}\npairs: [\"H-H\", \"F-F\", \"H-F\", \"F-H\"]\n"
        f"temperatures: {temperatures}\nruns: [nvt_inter]\n")
    table = NMRD(tmp_path / "nmrd.yaml").plan()
    print(table)
    assert table["status"][0] == "use master_curve" and table["T/K"][0] == 253
    assert np.isfinite(table["d2/D' / ns"]).all() and np.isfinite(table["box / nm"]).all()
