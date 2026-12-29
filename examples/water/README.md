# Water example

Two parts: the profile from the correlation functions of the paper (*Quick start*, 8192 molecules, seconds), and the full
way from an MD run to the profile (sections 1 to 5, 2048 molecules, hours).

The run of sections 1 to 5: 2048 TIP4P/2005 water molecules, NVT, 298 K: the liquid of Paschek et al., J. Chem. Phys. 160,
074102 (2024), with the input of their code FreeDRelax (`MD/2048/298K`). The example checks the
method on a simple liquid before it is used on ionic liquids.

| File | Content |
| --- | --- |
| `md.mdp` | GROMACS 2021 parameters (those of FreeDRelax `SIMXX.mdp`); 20 ns, H atoms every 0.1 ps |
| `topol.top` | TIP4P/2005 |
| `md.sbatch` | the MD run on a PCI GPU node (platzhirsch or wildsau) |
| `nmrd.sbatch`, `nmrd_run.py` | the NMRD stage: compute and profile on platzhirsch |
| `nmrd.yaml` | what md2nmrdp computes from the run |
| `quickstart.py`, `quickstart.yaml`, `data/<T>K/nmrd.npz` | the profiles at 273 and 298 K from the stored correlation functions of the paper (8192 molecules), no trajectory needed |
| `convert_paper.py` | made `data/<T>K/nmrd.npz` from the files of the paper |
| `experiment.csv` | measured R₁ and the split derived from mixtures, with sources |
| `run/` | output, not in git |

## Quick start

```bash
python examples/water/quickstart.py       # from the repository root, seconds
```

It prints R₁ of ¹H next to experiment and draws the figures of the main README. The settings are those of
Paschek 2024 (`diffusion: yeh-hummer`), and the result is that of its N = 8192 rows:

| R₁(0) / s⁻¹ | md2nmrdp, 273 K | paper, 273 K | md2nmrdp, 298 K | paper, 298 K |
| --- | --- | --- | --- | --- |
| intra | 0.381 | 0.382 | 0.176 | 0.176 |
| inter | 0.289 | 0.292 | 0.139 | 0.139 |
| total | 0.670 | 0.674 | 0.315 | 0.315 |

Against experiment:

| R₁ / s⁻¹ | md2nmrdp | experiment | ratio |
| --- | --- | --- | --- |
| 273 K, total, 28 MHz | 0.661 | 0.578 (measured) | 1.14 |
| 298 K, total, 28 MHz | 0.312 | 0.280 ± 0.003 (measured) | 1.11 |
| 298 K, intra, 20 MHz | 0.176 | 0.170 (derived from mixtures) | 1.04 |
| 298 K, inter, 20 MHz | 0.136 | 0.110 (derived from mixtures) | 1.24 |

**Why the simulation is too high.** The cause is the water model (Paschek et al., arXiv:2411.12545):

- The intramolecular part is too large. The rigid H-H distance of 0.1514 nm should be 0.1541 nm (R₁ ∝ r⁻⁶, about −10 %), and the
  molecule turns too slowly because the hydrogen nuclei are classical (τ = 2.48 ps, 2.16 ps with quantum nuclei, −13 %).
  Corrected, and adjusted to the measured diffusion: 0.140 s⁻¹.
- The intermolecular part is robust, 0.138 to 0.145 s⁻¹ for three different liquid structures; here 0.136 s⁻¹ at 28 MHz.
- The corrected sum at 28 MHz is 0.278 s⁻¹ and agrees with the measured total. Both parts are then almost equal, so the older split
  0.170 + 0.110 is doubtful, and the good match of the intramolecular part above is accidental.

The rest of this page makes a profile from the start, with 2048 molecules. All commands run from this directory, on mundo. Nothing computes on mundo: every step goes through Slurm.

## 1. Start configuration

The start configuration is GPL-3 data of FreeDRelax and is not stored here. Fetch it once (it
comes with the reference data of the tests):

```bash
bash ../../tests/data/fetch_freedrelax.sh
```

## 2. Smoke run (100 ps, about 1 minute)

```bash
OUT=run/smoke sbatch md.sbatch -nsteps 100000
```

Arguments after `md.sbatch` go to `gmx mdrun`. The job log is `water-md-<job>.out`; GROMACS writes
`run/smoke/run.log` and `md.log`. Checked on 2026-12-21 (job 282419, wildsau, one GTX TITAN X):
124 ns/day, 298.0 K mean, 16 MB of trajectory per 100 ps.

## 3. Production (20 ns, about 4 hours)

```bash
sbatch md.sbatch
```

Output in `run/298K/nvt/`: `md.xtc` (4096 H atoms, every 0.1 ps, 3.3 GB), `hw.gro` (structure of
the H atoms, with residue numbers), `md.tpr`, `md.edr`, `md.log`, `md.cpt`. The start
configuration is already equilibrated at 298 K (FreeDRelax production). The job fits the 6 h limit of
`nvidia_HP`; for a longer run use `sbatch -p nvidia -t 12:00:00 md.sbatch`.

## 4. Profile (about 30 minutes on platzhirsch)

`run/298K/nvt/` holds `md.tpr` of all atoms next to `hw.gro` of the H atoms. md2nmrdp uses the topology with
as many atoms as `md.xtc` (`hw.gro`); the analysis still reads its own folder of links, so that its `nmrd.npz`
lives apart from the MD output (once):

```bash
mkdir -p run/analysis/298K/nvt
ln -s ../../../298K/nvt/hw.gro ../../../298K/nvt/md.xtc run/analysis/298K/nvt/
sbatch nmrd.sbatch            # compute (G(t), G(0), MSD) and profile; log water-nmrd-<job>.out
sbatch nmrd.sbatch run        # profile only, from run/analysis/298K/nmrd.npz
```

`nmrd.yaml` declares the two H of a water as one group (`groups: {water: {OH2: hw}}`): `hw.gro` has no
bonds. `nmrd_run.py` prints the groups, `plan()`, `corrections().table()` and the ¹H profile, and writes
`run/results/profile.npz` and `profile.png`. A driver script that calls `compute` needs
`if __name__ == "__main__":`, because the worker processes import it again.

Checked on 2026-12-21 (job 282454, platzhirsch, 32 CPUs): 29 min, 14.6 GB peak memory; 1000 time
origins, lags up to 5 ns, followed pairs inside R = 1.5 nm.

## 5. Result and comparison with Paschek 2024 (N = 2048, 298 K)

Like with like: the 2048 rows of Tables I to III; τ_G(inter) and R₁,inter of P use D₀ (Yeh-Hummer,
η = 0.855 mPa s) in the model part and D' = 2 D_E of the box in the difference, which is
`diffusion: yeh-hummer` here; `diffusion: msd` (the default, D' of the box in both parts) is given
next to it. P integrates the intra difference up to t* = 5 ps, the package up to the end of the KWW fit window
(100 ps).

| Quantity | md2nmrdp | Paschek 2024 | Deviation |
| --- | --- | --- | --- |
| d_HH / nm | 0.1930 | 0.193 | 0 |
| D_E / 10⁻⁹ m² s⁻¹ (box) | 2.145 ± 0.011 (0.1 to 5 ns) | 2.12 (15 to 200 ps) | +1.2 % |
| D₀ / 10⁻⁹ m² s⁻¹ (Yeh-Hummer) | 2.329 | 2.31 | +0.8 % |
| Δτ_G(inter) / ps | 0.518 ± 0.006 | 0.52 | −0.4 % |
| τ_G(inter) / ps, yeh-hummer (msd) | 4.073 (4.377) | 4.10 | −0.7 % |
| KWW A, τ_K / ps, β | 0.784, 2.96, 0.895 | 0.771, 3.02, 0.908 | |
| τ(intra) / ps, t* = 5 ps (package: 100 ps) | 2.475 ± 0.002 (2.481 ± 0.008) | 2.47 | +0.2 % |
| R₁,inter(0) / s⁻¹, yeh-hummer (msd) | 0.1351 (0.1452) | 0.136 | −0.7 % |
| R₁,intra(0) / s⁻¹, t* = 5 ps | 0.1757 | 0.175 | +0.4 % |
| R₁(0) / s⁻¹ | 0.3108 | 0.311 | −0.1 % |
| R₁ at ω = 400 Mrad s⁻¹ (63.7 MHz) / s⁻¹ | 0.3062 | 0.314 (N → ∞, Table IV) | −2.5 % |

r_HH from G(0) intra is 0.15139 nm, the geometry of TIP4P/2005 (P uses 0.1514 nm). The
`R1_R2_comb/example` of FreeDRelax uses 0.1561 nm (R₁,intra(0) = 0.146 s⁻¹); Table III of P uses 0.1514 nm.
Read as ν = 400 MHz instead of ω, the high-field total is 0.2991 s⁻¹ (−4.7 %).
P states no statistical errors; the errors here are standard errors over 10 blocks of time origins.

Before commit 04f5ce6 the package integrated the intra difference up to t_max = 5 ns: τ(intra) = 2.41 ± 0.30 ps
and a noisy intra dispersion. It now stops at the end of the KWW fit window: τ(intra) = 2.481 ± 0.008 ps,
R₁(¹H) = 0.3212 ± 0.0006 s⁻¹ at 0.01 MHz with `diffusion: msd`.
