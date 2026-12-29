"""Freeze the numbers of md2nmrdp 0.1 (class ``DDrelax`` of 2023) on p222h_ntf2 at 298 K.

Reproduces the 2023 notebook ``Analysis_ntf2/ddrelax/eval_ddrelax_p222h_ntf2.ipynb`` of the
investigation project 4_phosphor_alkyl_il: G2 tables of the ``inter`` regime, g(r) for d, spin
densities from the box of ``nvt_inter``, spectral density, R1 of 1H, 19F, 31P on 50 1H Larmor
frequencies from 10 kHz to 0.5 THz. The ``short`` and ``long`` regimes are loaded and transformed
too, so their G2 and J are frozen as well. The 2023 defects (factor 2 in the frequency axis, field
axis from the 1H gamma for every nucleus) are frozen as they are.

Run (old env md2nmrd, through Slurm)::

    sbatch tests/freeze_v01.sbatch
"""
import datetime
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy

import md2nmrdp.nmrd as nmrd
import md2nmrdp.utils as nmrdu

SYSTEM_PATH = Path("/data_2/ptc/emock/projects/4_phosphor_alkyl_il/p222h_ntf2")
TEMPERATURE = 298
OUT = Path(__file__).parent / "data" / "v01_p222h_ntf2_298K.npz"

REGIMES = {"short": "s", "inter": "i", "long": "l"}
N_REDUCED = 400  # points of the log-spaced grid on which G2 and J are stored

PATTERN = {"intra_HH_cat": ["HC1", "HX1", "HP1"],
           "intra_HP_cat": ["HC1", "HX1", "HP1"],
           "intra_PH_cat": ["P31"],
           "intra_FF_ani": ["F1"],
           "inter_FH_anicat": ["F1"],
           "inter_HF_catani": ["HC1", "HX1", "HP1"],
           "inter_HH_catcat": ["HC1", "HX1", "HP1"],
           "inter_FF_aniani": ["F1"]}
PATTERN_RDF = {**PATTERN, "inter_PH_catcat": [], "inter_PF_catani": []}
N_SPIN = {"inter_FH_anicat": 512 * 16, "inter_HF_catani": 512 * 6,
          "inter_HH_catcat": 511 * 16, "inter_FF_aniani": 511 * 6,
          "inter_PH_catcat": 511 * 16, "inter_PF_catani": 512 * 6,
          "intra_HH_cat": 15, "intra_HP_cat": 1, "intra_PH_cat": 16, "intra_FF_ani": 5}
NUCLEI = {"H": ["intra_HH_cat", "intra_HP_cat", "inter_HF_catani", "inter_HH_catcat"],
          "F": ["intra_FF_ani", "inter_FH_anicat", "inter_FF_aniani"],
          "P": ["intra_PH_cat"]}
FREQ_HZ = np.geomspace(1e4, 0.5e12, 50)


def _log_index(n):
    """Return indices 0 and about N_REDUCED log-spaced indices up to n - 1."""
    return np.unique(np.r_[0, np.geomspace(1, n - 1, N_REDUCED).round().astype(int)])


def compute(system_path=SYSTEM_PATH):
    """Run DDrelax as the 2023 notebook does and return the numbers as a flat dict of arrays."""
    T = TEMPERATURE
    p = nmrd.DDrelax(system=system_path.name, resname_dict={"cat": "TEP", "ani": "NTF2"},
                     Temp=[T], interactions=PATTERN.keys())
    for regime, s in REGIMES.items():
        files = nmrdu.find_filepaths(system_path=str(system_path), Temp=[T], stype=f"g2_{regime}",
                                     pattern=PATTERN)
        p.convert_files(filedict=files, stype=regime)
        p.calc_sdf(stype=s)
    p.calc_spin_density(path=str(system_path), job_dir="nvt_inter", n_spin_dict=N_SPIN)
    rdf_files = nmrdu.find_filepaths(system_path=str(system_path), Temp=[T], job_dir="rdf",
                                     stype="ddrelax", collect_total=True, pattern=PATTERN_RDF)
    p.convert_files(filedict=rdf_files, stype="rdf")
    p.calc_doac(n_spin_dict=N_SPIN)
    for nuc, ia in NUCLEI.items():
        p.calc_Dprofile(relevant_ia=ia, restype=nuc, freq_list=FREQ_HZ)

    pairs = list(PATTERN)
    out = {"pairs": np.array(pairs), "freq_list_Hz": FREQ_HZ}
    for regime, s in REGIMES.items():
        t, g2 = getattr(p, f"ts{s}"), getattr(p, f"g2{s}")[T]
        k = _log_index(len(t))
        out[f"t_ps_{regime}"] = t[k]
        out[f"g2_{regime}"] = np.array([g2[q][k] for q in pairs])
        out[f"g2_0_{regime}"] = np.array([getattr(p, f"dist{s}")[T][q] for q in pairs])
        out[f"tau_ps_{regime}"] = np.array([getattr(p, f"tau{s}")[T][q] for q in pairs])
        f, J = getattr(p, f"freq{s}"), getattr(p, f"sdf{s}")[T]
        k = _log_index(len(f))
        out[f"freq_Hz_{regime}"] = f[k]
        out[f"J_{regime}"] = np.array([J[q][k] for q in pairs])
    rdf_pairs = list(PATTERN_RDF)
    out["rdf_pairs"] = np.array(rdf_pairs)
    out["d_A"] = np.array([p.doaci[T][q] for q in rdf_pairs])
    out["Iab"] = np.array([p.Iabi[T][q] for q in rdf_pairs])
    spin_pairs = [q for q in N_SPIN if q.startswith("inter")]
    out["spin_density_pairs"] = np.array(spin_pairs)
    out["spin_density_A3"] = np.array([p.spin_densityi[T][q] for q in spin_pairs])
    out["box_length_A"] = np.array(p.box_lengthi[T][spin_pairs[0]])
    for nuc, ia in NUCLEI.items():
        R1, R1_ext = getattr(p, f"R1i{nuc}")[T], getattr(p, f"R1_extremei{nuc}")[T]
        out[f"R1_{nuc}_pairs"] = np.array(ia)
        out[f"R1_{nuc}"] = np.array([np.asarray(R1[q], dtype=float) for q in ia])
        out[f"R1_{nuc}_total"] = out[f"R1_{nuc}"].sum(axis=0)
        out[f"R1_extreme_{nuc}"] = np.array([float(R1_ext[q]) for q in ia])
    return out


def provenance():
    """Return git commit, sha256 of the working-tree nmrd.py and of its git diff, versions and host."""
    path = Path(nmrd.__file__)
    repo = path.parent.parent
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, check=True).stdout
    return {"meta_git_commit": git("rev-parse", "HEAD").decode().strip(),
            "meta_nmrd_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "meta_nmrd_diff_sha256": hashlib.sha256(git("diff", "md2nmrdp/nmrd.py")).hexdigest(),
            "meta_versions": f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}",
            "meta_host": platform.node(),
            "meta_date": datetime.datetime.now().isoformat(timespec="seconds"),
            "meta_system_path": str(SYSTEM_PATH)}


if __name__ == "__main__":
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out = compute() | provenance()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **{k: np.asarray(v) for k, v in out.items()})
    for k, v in out.items():
        if k.startswith("meta_"):
            print(f"{k}: {v}")
    print("d / A:", dict(zip(out["rdf_pairs"], out["d_A"].round(4))))
    print("spin density / A^-3:", dict(zip(out["spin_density_pairs"], out["spin_density_A3"])))
    for nuc in NUCLEI:
        for i in (0, 20, 35, 49):
            print(f"R1 {nuc} at {FREQ_HZ[i]:.3g} Hz: {out[f'R1_{nuc}_total'][i]:.6g} s^-1")
    print(f"written {out_path}")
