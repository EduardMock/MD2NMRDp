"""Convert the correlation functions of Paschek et al., J. Chem. Phys. 160, 074102 (2024) to md2nmrdp files.

8192 TIP4P/2005 molecules, 273 and 298 K. Inter: 512 reference protons, minimum image, 1 ns, every 10 fs. Intra: reorientation of
all H-H vectors of the same run. MSD of the centres of mass and D: 10 ns run. Writes data/<T>K/nmrd.npz (needed once;
the files are in git). Run: python examples/water/convert_paper.py <folder NVT/8192 of the paper> <T>
"""
import sys
from pathlib import Path

import numpy as np

from md2nmrdp.correlation import Correlations, _log_bins, save

source, T = Path(sys.argv[1]), int(sys.argv[2])
N, BLOCKS = 8192, 8
L = {273: 6.25847e-9, 298: 6.26388e-9}[T]                  # box, m
R_HH_A = 1.514                                             # rigid H-H distance of TIP4P/2005


def second_column(path):
    return np.loadtxt(path, usecols=1, dtype=np.float32)


# G(t): the files hold one proton per partner molecule, the partner has two
files = sorted((source / f"dipolcorrel/inter/{T}K").glob("g2_inter_*.dat"))
inter = np.array([np.mean([second_column(f) for f in files[b::BLOCKS]], 0, dtype=float) for b in range(BLOCKS)]) * 2e60
intra = np.full_like(inter, np.nan)
intra[0] = second_column(source / f"dipolcorrel/intra/veccor_{T}K.dat").astype(float) * R_HH_A**-6 * 1e60
t, g = _log_bins(np.arange(inter.shape[1]) * 1e-14, np.array([intra, inter]))

t_msd, msd = np.loadtxt(source / f"msd/msd_cms_{T}K.dat", unpack=True)
t_msd, msd = _log_bins(t_msd[:12501] * 1e-12, msd[:12501] * 1e-18)          # up to a quarter of 10 ns
D = dict(np.loadtxt(source / "msd/diff.dat"))[T]

pair = np.array(["OH2", "OH2"])
out = Path(__file__).resolve().parent / f"data/{T}K"
out.mkdir(parents=True, exist_ok=True)
save(out / "nmrd.npz", [Correlations(
    run="nvt", temperature_K=float(T), estimator="minimum-image", box_m=np.full(3, L), run_s=1e-9, t_s=t, g_m6=g,
    g0_m6=g[..., 0], observed=pair, partner=pair, observed_residue=np.array(["water"] * 2),
    partner_residue=np.array(["water"] * 2), contribution=np.array(["intra", "inter"]), nuclei=np.array(["H-H"] * 2),
    partner_density_m3=np.array([np.nan, 2 * (N - 1) / L**3]), r_max_m=np.array([np.inf, np.nan]),
    groups=np.array(["OH2"]), group_residue=np.array(["water"]), group_nucleus=np.array(["H"]),
    group_spins=np.array([2 * N]), residues=np.array(["water"]), diffusion_m2_s=np.array([[D]]), msd_t_s=t_msd,
    msd_m2=msd[None, None], provenance="Paschek et al., J. Chem. Phys. 160, 074102 (2024), N = 8192, "
    f"{len(files)} reference protons, minimum image")])
print(T, "K:", len(files), "files, D =", D)
