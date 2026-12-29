"""Convert the 2023 G2 tables of the test system p222h_ntf2 into one file per temperature (PLAN.md WP5).

Reads ``<system>/<T>K/dipole_relax/g2_<regime>/`` once and keeps each regime as its own run
(``nvt_short``, ``nvt_inter``, ``nvt_long``). Box and run length come from the DCD headers of
``<system>/<T>K/nvt_<regime>/traj/`` (not from ``myjob.def``: the ``nvt_inter`` box differs from it), D from
``results/msd/diff_p222h_ntf2.dat``, the groups from the PSF (RDKit). Prints, per run, what was read and how
much the log-time averaging changes the correlation time of two tables; writes ``<out>/<T>K.npz``.

Run from the repository root: sbatch tests/convert_p222h_ntf2.sbatch
"""
import sys
import time
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.coordinates.DCD import DCDReader

from md2nmrdp.correlation import load, read_tables, save
from md2nmrdp.system import equivalent_groups

PROJECT = Path("/data_2/ptc/emock/projects/4_phosphor_alkyl_il")
SYSTEM = PROJECT / "p222h_ntf2"
RESIDUES = {"cation": "TEP", "anion": "NTF2"}
REGIMES = ("short", "inter", "long")


def groups_and_molecules():
    """Symmetry-equivalent groups of one molecule of each residue, and the number of molecules."""
    u = mda.Universe(str(SYSTEM / "forcefield" / "p222h_ntf2.psf"))
    groups, molecules = {}, {}
    for key, resname in RESIDUES.items():
        residues = u.select_atoms(f"resname {resname}").residues
        molecules[key] = len(residues)
        for nucleus in ("H", "F", "P"):
            for name, index in equivalent_groups(residues[0].atoms, nuclei=(nucleus,)).items():
                groups[name] = (key, nucleus, tuple(u.atoms[index].names))
    return groups, molecules


def run_info(T, regime):
    """Box (m), run length (s) and frame spacing (ps) of one run, from the header of its first DCD file."""
    files = sorted((SYSTEM / f"{T}K" / f"nvt_{regime}" / "traj").glob("sim_*.dcd"))
    if not files:
        raise FileNotFoundError(f"no DCD files in {SYSTEM / f'{T}K' / f'nvt_{regime}' / 'traj'}")
    r = DCDReader(str(files[0]))
    return dict(box_m=r.ts.dimensions[:3] * 1e-10, run_s=len(files) * r.n_frames * r.ts.dt * 1e-12), r.ts.dt


def tau_change(c, directory):
    """Relative change of int G dt / G(0) by the log-time averaging: one inter and one intra table."""
    out = []
    for name, sel in (("inter_HH_catcat_1_major.dat", (c.contribution == "inter") & (c.nuclei == "H-H")),
                      ("intra_HH_cat_HC1_total.dat", (c.contribution == "intra") & (c.observed == "CH3") & (c.nuclei == "H-H"))):
        t, g = np.loadtxt(directory / name, usecols=(0, 1), unpack=True)
        row = np.flatnonzero(sel)[0]
        cum = np.r_[0, np.cumsum(np.diff(t) * (g[1:] + g[:-1]) / 2)] / g[0]
        for t_max_ps in (100.0, 1000.0, t[-1]):
            k = c.t_s <= t_max_ps * 1e-12
            t_end = c.t_s[k][-1] * 1e12                                       # compare up to a point of both grids
            binned = np.trapezoid(c.g_m6[row, 0, k], c.t_s[k]) / c.g0_m6[row, 0] * 1e12
            out.append(f"{name[:5]} to {t_end:.4g} ps {binned / np.interp(t_end, t, cum) - 1:+.1e}")
    return ", ".join(out)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    groups, molecules = groups_and_molecules()
    print("groups:", {n: (r, nuc, len(a)) for n, (r, nuc, a) in groups.items()}, "molecules:", molecules)
    D = {int(T): {"cation": dc * 1e-10, "anion": da * 1e-10}
         for T, dc, da in np.loadtxt(PROJECT / "results" / "msd" / "diff_p222h_ntf2.dat")}
    for folder in sorted(SYSTEM.glob("*K/dipole_relax")):
        T = int(folder.parent.name[:-1])
        runs = []
        for regime in REGIMES:
            start = time.perf_counter()
            try:
                info, dt_ps = run_info(T, regime)
                c = read_tables(folder / f"g2_{regime}", groups, molecules, run=f"nvt_{regime}", temperature_K=T,
                                diffusion_m2_s=D.get(T, {}), **info)
            except (ValueError, FileNotFoundError) as e:
                print(f"{T} K nvt_{regime}: not converted: {e}", flush=True)
                continue
            runs.append(c)
            print(f"{T} K nvt_{regime}: {len(c.observed)} rows, {c.g_m6.shape[1]} blocks, {len(c.t_s)} times to "
                  f"{c.t_s[-1] * 1e9:.3g} ns (table step {c.t_s[1] * 1e12:g} ps, DCD {dt_ps:g} ps), box "
                  f"{c.box_m[0] * 1e10:.4f} A, run {c.run_s * 1e9:.4g} ns, read in {time.perf_counter() - start:.1f} s; "
                  f"tau change {tau_change(c, folder / f'g2_{regime}')}" + ("; CUT" if "cut" in c.provenance else ""), flush=True)
        if runs:
            save(out / f"{T}K.npz", runs)
    for f in sorted(out.glob("*K.npz")):
        start = time.perf_counter()
        runs = load(f)
        print(f"load {f.name}: {time.perf_counter() - start:.3f} s, {f.stat().st_size / 1e6:.1f} MB, runs {', '.join(runs)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
