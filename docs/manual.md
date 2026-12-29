# md2nmrdp manual

Version 1.0.0.dev0. This manual describes the calls as they exist in the code. Every code block is
either runnable as shown (marked **runs without data**) or needs your own data (marked **needs data**,
with what it needs). The worked example is `examples/water`; section 5.5 walks through it.

Contents

1. [What you get](#1-what-you-get)
2. [Install](#2-install)
3. [The config file](#3-the-config-file)
4. [Plan the simulation](#4-plan-the-simulation)
5. [The trajectory stage on a cluster](#5-the-trajectory-stage-on-a-cluster)
6. [Profiles](#6-profiles)
7. [The checks, their messages, and what to do](#7-the-checks-their-messages-and-what-to-do)
8. [Experiment and diffusion](#8-experiment-and-diffusion)
9. [Method](#9-method)
10. [Old data: text tables and time regimes](#10-old-data-text-tables-and-time-regimes)
11. [All public calls](#11-all-public-calls)

Symbols used throughout: R₁ longitudinal relaxation rate (s⁻¹); ν Larmor frequency (MHz), ω = 2πν
(rad s⁻¹); G(t) dipolar correlation function (m⁻⁶); d distance of closest approach (nm);
D' = D_i + D_j relative diffusion coefficient of a pair of molecules (m² s⁻¹); τ correlation time (ps).

---

## 1. What you get

From one MD run per temperature, md2nmrdp gives:

- **The profile**: R₁(ν) of each nucleus (¹H, ¹⁹F, ³¹P) and temperature, on a log-spaced grid of
  Larmor frequencies, with a standard error at each frequency.
- **The contributions**: R₁ split into intramolecular and intermolecular parts, into pairs of nuclei
  (H-H, H-F, ...), into observed groups (which spins relax: CH₃, CH₂, ...) and into partner groups
  (which spins cause the relaxation). The parts of a split add up to the total.
- **The corrections**: one table row per pair of groups and temperature with the model parameters
  (d, D', τ, KWW parameters, ...), the run length in units of d²/D' and whether the result converged.
- **The checks**: runs that do not fit together, gaps between time regimes and unconverged results
  are refused with a message that names the reason and the remedy (chapter 7).
- **Provenance**: each rate carries one line that says which runs, windows, box, estimator, cut-off,
  G(0), model and largest time were used.
- **Experiment**: FFC profiles loaded next to the simulated ones, one scaling factor per nucleus and
  temperature, residuals; D' from the low-field slope; BPP, Cole-Davidson and VFT fits; master curves.

The work has two stages:

| Stage | Call | Time | Where |
| --- | --- | --- | --- |
| Trajectory stage | `NMRD(config).compute(temperature=T)` | minutes to hours per temperature | a cluster job, all CPUs of one node |
| Profile stage | `NMRD(config).run()` | seconds | anywhere the files can be read |

The trajectory stage writes one file per temperature, `<root>/<T>K/nmrd.npz`. The profile stage
reads these files only. You can change the correction, the fields and the pairs of interest and
rerun the profile stage without touching the trajectory again (exception: `msd_fit_ns`, section 3.3).

---

## 2. Install

### 2.1 Requirements

Python 3.11 or newer, numpy, scipy, matplotlib, MDAnalysis, RDKit, PyYAML (pytest for the tests).
`pyproject.toml` declares exactly these dependencies.

### 2.2 A micromamba environment

```bash
git clone https://github.com/EduardMock/MD2NMRDp.git
cd MD2NMRDp
git checkout v1
micromamba create -p /path/to/envs/md2nmrdp -c conda-forge \
    python=3.14 numpy scipy matplotlib mdanalysis rdkit pyyaml pytest
micromamba activate /path/to/envs/md2nmrdp
```

Then link the repository into the environment. Two ways, both make edits of the code effective at once:

```bash
# a) pip, editable, without touching the dependencies installed above
pip install -e . --no-deps

# b) a .pth file in site-packages that holds the path of the repository (no pip, no copy)
python -c "import site; print(site.getsitepackages()[0])"      # prints the site-packages folder
echo "$PWD" > /path/to/envs/md2nmrdp/lib/python3.14/site-packages/md2nmrdp.pth
```

`pip install -e .` without `--no-deps` would install the dependencies from PyPI instead (not tested);
RDKit and MDAnalysis are easier to get from conda-forge.

Check (**runs without data**):

```python
import md2nmrdp
print(md2nmrdp.__version__)            # 1.0.0.dev0
from md2nmrdp import NMRD, Profile, FFC
```

### 2.3 At the PCI group in Rostock

The environment exists and links this repository with a `.pth` file:

```bash
eval "$(/home/ptc/emock/.local/opt/mundo/bin/micromamba shell hook -s bash)"
micromamba activate /data_2/ptc/emock/envs/md2nmrdp
```

Its spec is `/data_2/ptc/emock/envs/md2nmrdp.yml`. Calculations run through Slurm on platzhirsch or
wildsau, never on mundo.

### 2.4 Tests

```bash
pytest                                  # from the repository root
sbatch scripts/pytest.sbatch            # Rostock PCI: the same through Slurm, log pytest-<job>.log
```

Tests that need reference data (the 2023 tables of the test system, FreeDRelax files) skip when the data
are missing; the data are not in git. `bash tests/data/fetch_freedrelax.sh` fetches the FreeDRelax files.

---

## 3. The config file

One YAML file (`nmrd.yaml`) says what was simulated. `NMRD("nmrd.yaml")` reads and checks it at once:
a missing or unknown key, an unknown nucleus or an unknown choice raises `ValueError` with the list of
valid values (section 7.1).

### 3.1 A complete example

```yaml
# nmrd.yaml
root:         data                       # folder with <T>K/<run>/; relative to this file
system:       my_liquid                  # a name for you; not used in the calculation
residues:     {cation: TEP, anion: NTF2} # your key: residue name in the topology
pairs:        ["H-H", "H-F", "F-F", "F-H"]
temperatures: [298, 318, 338, 358]       # K
runs:         [nvt]                      # one run per temperature (old data: several, chapter 10)
fields_MHz:   {min: 0.01, max: 400, n: 200}

correction:
  inter:        hwang-freed
  intra:        kww
  diffusion:    msd
  msd_fit_ns:   [1, 10]
  kww_fit_ps:   {H-H: [200, 2000], F-F: [200, 2000]}
  master_curve: [318, 338, 358]          # optional, section 7.4

estimates:                               # optional, for plan() before the simulation
  d_nm: 0.3
  D_inter_m2_s: {298: 2.0e-11, 318: 4.5e-11, 338: 8.0e-11, 358: 1.3e-10}
```

### 3.2 Required keys

| Key | Type, unit | Meaning |
| --- | --- | --- |
| `root` | path | Folder that holds `<T>K/<run>/` with the trajectories. Relative paths are relative to the folder of the config file. `compute` writes `<root>/<T>K/nmrd.npz`. |
| `system` | text | A name for you. Not used in the calculation. |
| `residues` | mapping | Your key for each kind of molecule and its residue name in the topology: `{cation: TEP, anion: NTF2}`, `{water: SOL}`. The keys are the names used in tables, `groups` and `with_diffusion`. |
| `pairs` | list of text | Pairs of nuclei, *observed-partner*: `"H-F"` is the relaxation of ¹H by ¹⁹F. Nuclei: `H`, `F`, `P`. A ¹H profile needs every pair that starts with `H`; the ¹⁹F profile needs `"F-H"` as well as `"F-F"`. `H-F` and `F-H` are computed once. |
| `temperatures` | list of numbers, K | Temperatures. Folder names are written with the shortest form: 298 → `298K`, 298.15 → `298.15K`. |
| `runs` | list of text | Name of the run folder(s) inside `<root>/<T>K/`. One run per temperature is the default. Several runs are for old data with time regimes (chapter 10). |

A single value is accepted where a list is expected (`temperatures: 298`).

### 3.3 Optional keys

| Key | Default | Unit | Meaning |
| --- | --- | --- | --- |
| `fields_MHz.min` | 0.01 | MHz | Lowest Larmor frequency of the grid. |
| `fields_MHz.max` | 400 | MHz | Highest Larmor frequency. |
| `fields_MHz.n` | 200 | – | Number of log-spaced points (at least 2). |
| `correction.inter` | `hwang-freed` | – | Model of the intermolecular part: `hwang-freed` or `none` (plain transform of the MD data, too low at low field; for comparison only). |
| `correction.intra` | `kww` | – | Model of the intramolecular part: `kww` or `none` (plain transform; fine where G(t) decays to zero inside the run). |
| `correction.diffusion` | `msd` | – | D' in the Hwang-Freed model: `msd` (D' of the same box, from the MSD) or `yeh-hummer` (finite-size corrected D' in the model part; needs `viscosity_mPas`). |
| `correction.msd_fit_ns` | `[1, 10]` | ns | Time window of the straight-line fit to the MSD. Must lie inside the first quarter of the run. **Used by `compute`**: a change needs `compute` again. |
| `correction.kww_fit_ps` | none | ps | Fit window of the KWW function per pair, `{H-H: [lo, hi]}`. Required for every pair that has intramolecular terms when `intra: kww`. The upper end is also where the intramolecular difference function ends (t*, section 9.4). |
| `correction.master_curve` | none | K | Two or more converged temperatures whose difference functions continue those of unconverged temperatures (section 7.4). Needed for `Profile.at`. |
| `correction.accept_unconverged` | none | K | Temperatures whose unconverged result you accept as it is. Marked in the corrections table and the provenance. |
| `correction.viscosity_mPas` | none | mPa s | `{T: η}` per temperature; needed by `diffusion: yeh-hummer`. |
| `groups` | found from the bonds | – | Own groups per residue key, replacing the automatic detection: `{water: {OH2: hw}}`, `{cation: {PH: "HP*", ethyl: ["HX*", "HC*"]}}`. Values are atom-name patterns (`*`, `?`, case-sensitive). Every spin atom of the residue must match exactly one group. |
| `estimates.d_nm` | none | nm | Guess of d for `plan()` before any file exists. |
| `estimates.D_inter_m2_s` | none | m² s⁻¹ | Guess of D' = D_i + D_j per temperature, `{298: 2.0e-11}`, for `plan()`. |

Notes:

- `fields_MHz` is the Larmor frequency **of the observed nucleus**. Each nucleus has its own axis: a
  ¹⁹F profile at 10 MHz is at the field where ¹⁹F resonates at 10 MHz, not where ¹H does.
- Numbers like `2e-11` (no dot) are read by YAML as text; the config reader converts them in
  `estimates`. Write `2.0e-11` elsewhere to be safe.

### 3.4 Files under `root`

```
<root>/
  298K/
    nvt/              one run: a topology and its trajectory (several files are read in natural order)
    nmrd.npz          written by compute, read by run and plan
  318K/
    ...
```

- Topologies: `psf`, `tpr`, `prmtop`, `parm7`, `data`, `pdb`, `gro`, searched in this order in the run
  folder and one folder below, and in `root`. Trajectories: `dcd`, `xtc`, `trr`, `nc`, `lammpstrj`.
- `compute` and `plan` take the first topology with as many atoms as the trajectory.
- `groups()` takes the first topology it finds (in `root`, then in the first run folder) without
  comparing atom counts, and refuses a folder with two topologies of the same type. Keep **one topology
  per run folder that matches its trajectory**, and nothing else of these types (section 5.5 shows how
  the water example does that).

---

## 4. Plan the simulation

### 4.1 The run-length rule

The intermolecular difference function (section 9) must reach its plateau inside the run. On the test
systems this needs a run of **100 to 250 times d²/D'**, where d is the distance of closest approach and
D' = D_i + D_j of the slowest intermolecular pair. Below 20 times, `run()` refuses the temperature
(section 7.3). d²/D' grows quickly on cooling: for an ionic liquid it is about 1 ns at 298 K and 12 ns at
253 K, so the run needed goes from about 100 ns to more than 1 µs.

### 4.2 `plan()`

`plan()` prints, per temperature, d²/D', the run needed, the run found, the frame spacing, the box
length and a status (**needs data**: the config, and either trajectories or `estimates`):

```python
from md2nmrdp import NMRD

print(NMRD("nmrd.yaml").plan())
# T/K  d2/D' / ns  run needed / ns  run found / ns  frames every / ps  box / nm            status
# 253       12.34     1200 to 3100              50                0.2       6.1  use master_curve
# 298       1.069       110 to 270              50                0.2     6.185     short by 53 %
# 358      0.2352         24 to 59              50                0.2     6.284                ok
```

Where the numbers come from, in this order:

1. `<root>/<T>K/nmrd.npz` (after `compute`): d from G(0), D' from the MSD, run, frame spacing, box.
2. The trajectory headers in `<root>/<T>K/<run>/`: run length, frame spacing, box. d and D' then come
   from `estimates`. For an XTC file MDAnalysis reads the whole file once to count frames (it writes an
   index `.<name>.xtc_offsets.npz` next to it); for long runs do this in a job.
3. Before any file exists: `estimates` only. Without them the status says which key to give.

| Status | Meaning |
| --- | --- |
| `ok` | The run covers at least 100 times d²/D'. |
| `short by x %` | Between 20 and 100 times. `run()` accepts it if the difference function converged; extend the run if you can. |
| `use master_curve` | Below 20 times. `run()` refuses it unless the config has `correction.master_curve` or `accept_unconverged` (section 7.4). |
| `no run` | No trajectory and no `nmrd.npz` for this temperature. |
| `give estimates...` | Neither a file nor `estimates` give d and D'. |

Before the first simulation, good estimates are d ≈ 0.2 to 0.3 nm for ¹H-¹H and the measured
self-diffusion coefficients: D' = 2D for like molecules, D_cation + D_anion for a cation-anion pair.

### 4.3 What to simulate and which atoms to write

- **One NVT run per temperature**, with the box fixed at the mean box of an NPT run at that temperature.
  `compute` refuses a box that changes (NPT) or is not orthorhombic.
- **Frames every 0.2 ps** are enough (a finer spacing changes τ by less than 0.3 %). Water needs
  0.1 ps (τ of a few ps); the general rule is 1/25 of the shortest correlation time of interest.
- **Atoms to write**: the NMR nuclei of your `pairs`, and the atoms the topology needs to identify them.
  Writing fewer atoms makes the trajectory and the work smaller. Two choices:
  - write **whole molecules** and give a topology with bonds (PSF, TPR, PRMTOP, DATA): the
    symmetry-equivalent groups are found automatically;
  - write **only the spins** (as the water example does with GROMACS `compressed-x-grps`) and a matching
    structure file (e.g. `gmx trjconv` of the same index group to `.gro`). This file has no bonds, so
    declare the groups in the config (`groups:`).
- The centre of mass of each molecule, used for the MSD, is computed from the atoms in the trajectory.
  With only the spins written it is the centre of the spins; this gives the same D for long times.
- **Box size**: the trajectory stage follows pairs out to R = min(1.5 nm, L/2). L of 4 nm or more is
  fine. The Hwang-Freed model needs no larger box.

### 4.4 Groups

`NMRD("nmrd.yaml").groups()` shows the symmetry-equivalent groups before any calculation (**needs data**:
a topology under `root`). For water with declared groups:

```
residue  group  nucleus  spins  atoms
  water    OH2        H      2  hw hw
```

Automatic groups come from the bond graph (RDKit canonical ranks without tie breaking). They are named
after the heavy neighbour, the spin element and the number of spins on it: `CH3`, `CH2`, `PH`, `CF3`,
`OH2`; a heavy spin gets its element (`P`); equal names get `a`, `b`, ... The graph gives constitutional
equivalence: diastereotopic atoms share a group. The total rate does not depend on the grouping, only
the split does. `spins` is the number per molecule.

---

## 5. The trajectory stage on a cluster

### 5.1 What `compute` does

`NMRD(config).compute(temperature=T)` (or `task=i`, the index into `temperatures`):

1. reads each run of the config once and writes the unwrapped positions of the spins to a temporary
   folder **in the current directory** (`positions.npy`, frames × spins × 12 bytes; 9.8 GB for the water
   example); the folder is removed at the end;
2. computes G(t) of every pair of groups of your `pairs`, intra- and intermolecular, at about 1000 time
   origins and 20 log-spaced lags per decade up to a quarter of the run, on all CPUs given to the job;
3. computes the MSD of the centres of mass and D from its slope inside `msd_fit_ns`
   (checked before step 2, so a wrong window fails in seconds, not hours);
4. writes `<root>/<T>K/nmrd.npz` and returns its path.

The cost grows with origins × lags × pairs inside R. Measured: water (4096 ¹H, 20 ns) 29 min on 32 CPUs,
14.6 GB peak memory; an ionic liquid at 298 K (50 ns, all ¹H, ¹⁹F, ³¹P) 22 CPU-h.

### 5.2 Rules for the script

- **The `__main__` guard is required.** `compute` starts worker processes that import your script again.
  Without the guard each worker would start the calculation again.
- **Run in the job's scratch directory** (`cd` there before Python starts): the positions file goes to the
  current directory, and a network file system is slow and shared.
- **CPUs**: `compute` uses every CPU the job may use (`--cpus-per-task`). Set `OMP_NUM_THREADS=1` so that
  numpy does not start extra threads in every worker.
- **Memory**: the positions file is memory-mapped; give the job about 1.5 times its size.
- **One temperature per job**: use a Slurm array, one task per temperature.

### 5.3 A driver script

`01_g2.py` (**needs data**):

```python
"""Trajectory stage of one temperature: G(t), G(0), MSD -> <root>/<T>K/nmrd.npz.
Run: sbatch --array=0-3 01_g2.slurm   (one task per temperature of nmrd.yaml)"""
import sys
from pathlib import Path

from md2nmrdp import NMRD

here = Path(__file__).resolve().parent

if __name__ == "__main__":
    print("wrote", NMRD(here / "nmrd.yaml").compute(task=int(sys.argv[1])))
```

`Path(__file__)` makes the script independent of the directory it runs in (the job runs in scratch).

### 5.4 A Slurm script

`01_g2.slurm`, after `examples/water/nmrd.sbatch`; change the partition, the environment path and the
resources for your cluster:

```bash
#!/bin/bash
#SBATCH -J g2
#SBATCH -o %x-%A_%a.out
#SBATCH --partition=nvidia_ph          # your partition
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --array=0-3                    # one task per temperature of nmrd.yaml
set -u
rootdir=$SLURM_SUBMIT_DIR
scratchdir=/scratch/${USER}.${SLURM_JOB_ID}
trap 'cd /; rm -rf "$scratchdir"' EXIT
mkdir -p "$scratchdir" && cd "$scratchdir"

set +u
eval "$(micromamba shell hook -s bash)"
micromamba activate /path/to/envs/md2nmrdp
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -u "$rootdir"/01_g2.py "$SLURM_ARRAY_TASK_ID"
```

Submit from the folder that holds the scripts: `sbatch 01_g2.slurm`. The result files go straight to
`<root>/<T>K/nmrd.npz`; nothing has to be copied back from scratch.

The profile stage takes seconds. Run it in a notebook or a second short job (`02_nmrd.py` with
`NMRD("nmrd.yaml").run()`, chapter 6).

### 5.5 The water example, step by step

`examples/water` runs the whole chain for 2048 TIP4P/2005 water molecules at 298 K (the liquid of
Paschek et al. 2024) on the PCI GPU nodes in Rostock (Slurm partitions `nvidia_HP`, `nvidia_ph`;
GROMACS 2021.4 paths in `md.sbatch`). On another cluster change the partitions, the GROMACS paths and
the environment path in `md.sbatch` and `nmrd.sbatch`. All commands run from `examples/water`.

1. **Start configuration** (once; GPL-3 data of FreeDRelax, not stored in this repository):

   ```bash
   bash ../../tests/data/fetch_freedrelax.sh
   ```

2. **Smoke run**, 100 ps, about 1 minute; checks GROMACS and the GPU:

   ```bash
   OUT=run/smoke sbatch md.sbatch -nsteps 100000
   ```

3. **Production**, 20 ns, about 4 hours. Writes `run/298K/nvt/`: `md.xtc` (the 4096 H atoms every
   0.1 ps, 3.3 GB), `hw.gro` (structure of the H atoms with residue numbers), `md.tpr` and others:

   ```bash
   sbatch md.sbatch
   ```

4. **An analysis folder with one matching topology.** `run/298K/nvt/` holds `md.tpr` and several
   structure files (`START.gro` and `md.gro` with all atoms, `hw.gro` with the H atoms). `compute` would
   pick `hw.gro` by its atom count, but `groups()` takes the first topology it finds, `md.tpr`, whose
   atoms do not match `md.xtc` (section 3.4). So the analysis reads a folder with links to the two H
   files only (once):

   ```bash
   mkdir -p run/analysis/298K/nvt
   ln -s ../../../298K/nvt/hw.gro ../../../298K/nvt/md.xtc run/analysis/298K/nvt/
   ```

   `nmrd.yaml` points `root` to `run/analysis` and declares the two H of a water as one group
   (`groups: {water: {OH2: hw}}`), because `hw.gro` has no bonds.

5. **Trajectory stage and profile**, about 30 minutes on 32 CPUs:

   ```bash
   sbatch nmrd.sbatch            # compute, then the profile; log water-nmrd-<job>.out
   sbatch nmrd.sbatch run        # later: the profile only, from run/analysis/298K/nmrd.npz
   ```

   `nmrd_run.py` prints the groups, `plan()`, the corrections table, every 20th row of the ¹H profile
   split into intra and inter, `diffusion()` and the provenance, and writes `run/results/profile.npz` and
   `run/results/profile.png`.

6. **Look at the result** (**needs data**: `run/results` of step 5):

   ```python
   from md2nmrdp import Profile

   profile = Profile.load("run/results")
   h = profile.sel(nucleus="H", temperature=298)
   print(h.R1_per_s[0], h.R1_err_per_s[0])          # 0.3212 +- 0.0006 s^-1 at 0.01 MHz
   print(profile.corrections().table())
   ```

   Expected (current code, 2026-12-21): d = 0.193 nm, D' = 4.29 × 10⁻⁹ m² s⁻¹ (D = 2.15 × 10⁻⁹ m² s⁻¹),
   τ(inter) = 4.38 ps, τ(intra) = 2.48 ps, run = 2300 d²/D' (converged). The comparison with Paschek 2024
   is in `examples/water/README.md`, section 5. A `profile.npz` written before commit 04f5ce6 (the
   one of job 282454) still has the intra difference function up to 5 ns: τ(intra) 2.41 ± 0.30 ps and
   R₁ = 0.3165 ± 0.021 s⁻¹ at 0.01 MHz. `sbatch nmrd.sbatch run` rewrites it in about a minute.

---

## 6. Profiles

All examples in this chapter **need data**: either the water example (`NMRD("examples/water/nmrd.yaml").run()`
or `Profile.load("examples/water/run/results")`, on which the water-type calls were run) or your own
`nmrd.npz` files. Calls that name `CH3`, `CF3`, `H-F` or `F-F` refer to an ionic liquid with these groups.

### 6.1 `run`

```python
from md2nmrdp import NMRD

profile = NMRD("nmrd.yaml").run()
print(profile)          # Profile: nuclei H, 298 K, 2 terms, 200 fields 0.01 to 1000 MHz
```

`run()` reads `<root>/<T>K/nmrd.npz` of every temperature, checks the runs (chapter 7), applies the
corrections and computes R₁ of every term on the field grid of the config. It refuses a temperature
without a file: `FileNotFoundError: 298 K: no .../298K/nmrd.npz. Run nmrd.compute(temperature=298) first.`

A **term** is the rate of one observed group caused by one partner group through one contribution
(intra or inter) at one temperature. A profile holds all terms; `sel` chooses some; the rate of a
selection is the population-weighted sum of its terms.

### 6.2 `sel`

```python
h = profile.sel(nucleus="H", temperature=298)
h.field_MHz              # Larmor frequency of 1H, MHz (200 values)
h.R1_per_s               # total R1 of 1H, s^-1
h.R1_err_per_s           # its standard error, s^-1
h.sel(contribution="inter").R1_per_s
h.sel(pair="H-F").R1_per_s                        # 1H relaxed by 19F
profile.sel(group="CH3", temperature=298).R1_per_s   # rate of the methyl protons (a resolved line)
profile.sel(group="CH3", temperature=298, partner="CF3", contribution="inter").R1_per_s
```

Keys: `nucleus` (`"H"`, `"F"`, `"P"`), `temperature` (K), `contribution` (`"intra"`, `"inter"`), `pair`
(`"H-F"`), `group` (observed group: gives the rate of these spins), `partner` (partner group). A wrong
key or value raises `ValueError` with the valid ones. `R1_per_s` needs one nucleus and one temperature
in the selection.

Other attributes: `profile.nuclei` (`['H']`), `profile.temperatures_K` (`[298.0]`), `profile.groups_table`
(group, nucleus, residue, spins in the box), `profile.terms` (one array per descriptor of the terms).

### 6.3 `table`

```python
h = profile.sel(nucleus="H", temperature=298)
print(h.table())                         # field/MHz, total, error
print(h.table(split="contribution"))     # field/MHz, intra, inter, total, error
```

| `split=` | Columns |
| --- | --- |
| `"contribution"` | intra, inter |
| `"pair"` | H-H, H-F, ... |
| `"group"` | each observed group, weighted by its share of the spins |
| `"partner"` | each partner group |

The parts add up to `total`. `error` is the standard error of the total. All R₁ in s⁻¹.

A table is a dictionary of columns (numpy arrays) that prints as text; it prints all rows. To see fewer
rows, or to write a CSV file:

```python
import numpy as np
from md2nmrdp.profile import Table

t = profile.sel(nucleus="H", temperature=298).table(split="contribution")
print(Table({k: v[::40] for k, v in t.items()}))      # every 40th field
# field/MHz   intra   inter   total      error
#      0.01  0.1761  0.1451  0.3212  0.0005708
#    0.1012  0.1761   0.145  0.3211  0.0005708
#     1.023  0.1761  0.1445  0.3206  0.0005708
#     10.35  0.1761  0.1431  0.3191   0.000571
#     104.7  0.1761  0.1384  0.3145  0.0005707
np.savetxt("R1_H_298K.csv", np.column_stack(list(t.values())), delimiter=",", header=",".join(t), comments="")
```

(Water at 298 K, `nmrd.run()` of the current code on the `nmrd.npz` of section 5.5.)

### 6.4 Corrections and provenance

```python
print(profile.corrections().table())
print(profile.corrections(pair="H-H", contribution="inter", temperature=298).table())
print(profile.sel(nucleus="H", temperature=298, contribution="inter").provenance)
```

Selection keys of `corrections`: `pair`, `temperature`, `contribution`, `group`, `partner`.
Columns of the corrections table:

| Column | Unit | Meaning |
| --- | --- | --- |
| `T/K`, `pair`, `group`, `partner`, `contribution` | | which term |
| `model` | | `hwang-freed`, `kww` or `none` |
| `converged` | | `yes`; `transferred` (master curve, 7.4), `accepted` (`accept_unconverged`), `interpolated` (`at`), `-` (intra and `none`). An unconverged result without one of these is refused. |
| `G0/nm-6` | nm⁻⁶ | G(0) per observed spin |
| `d/nm` | nm | distance of closest approach |
| `D'/1e-11 m2/s` | 10⁻¹¹ m² s⁻¹ | D' = D_i + D_j from the MSD |
| `D'model/1e-11 m2/s` | 10⁻¹¹ m² s⁻¹ | D' in the model part (differs with `yeh-hummer`) |
| `t_tr/ns` | ns | trusted time of minimum-image tables (old data only) |
| `tau_model/ps`, `dtau/ps`, `tau/ps`, `error/ps` | ps | τ of the model, integral of the difference function, τ = J(0), standard error of τ |
| `run/(d2/D')` | | run length in units of d²/D' |
| `A`, `tau_K/ps`, `beta` | –, ps, – | KWW parameters (intra) |
| `t_max/ns` | ns | where the difference function ends |
| `f_ecc` | | τ_model/τ; d·f_ecc is the d a Hwang-Freed fit to FFC data would give |

The provenance is one line per term, for example (water, inter):

```
H-H inter OH2->OH2 | 298 K | runs nvt 0 to 5000 ps (box 3.9460 nm) | estimator followed, R = 1.5 nm |
G(0) 3.882e+58 m^-6 from lag 0 + uniform liquid beyond R | model hwang-freed: d 0.1930 nm, D' 4.291e-09 m2/s |
t_max 5 ns | md2nmrdp 1.0.0.dev0
```

### 6.5 `plot`

```python
fig = profile.plot()                                 # one panel per nucleus, one colour per temperature
fig.savefig("profile.png", dpi=150)
profile.sel(nucleus="H", temperature=298).plot()     # one nucleus, one temperature
```

`plot` draws the total R₁ on log axes, each nucleus on its own Larmor frequency, and returns the
matplotlib figure. With `experiment=` it adds measured data (chapter 8). It draws totals only; to plot
the parts, use a table:

```python
import matplotlib.pyplot as plt

t = profile.sel(nucleus="H", temperature=298).table(split="contribution")
fig, ax = plt.subplots()
for part in ("intra", "inter", "total"):
    ax.plot(t["field/MHz"], t[part], label=part)
ax.set(xscale="log", xlabel="ν(¹H) / MHz", ylabel="R₁ / s⁻¹")
ax.legend()
fig.savefig("H_298K_parts.png")
```

All figures of the package use the style of the PCCP papers. For your own figures:
`plt.style.use(md2nmrdp.plotting.STYLE)` after `import md2nmrdp.plotting`.

On a cluster node without a display set `MPLBACKEND=Agg`.

### 6.6 `save` and `load`

```python
profile.save("results/")                 # writes results/profile.npz
profile = Profile.load("results/")       # from md2nmrdp import Profile
```

The file holds every term, its error, the corrections, the provenance and the difference functions, so a
loaded profile supports every call of this chapter and chapter 8, including `at` and `with_diffusion`.

### 6.7 Models and temperature superposition

Fit a model to the profile of one nucleus and temperature:

```python
h = profile.sel(nucleus="H", temperature=298)
fit = h.fit("cole-davidson")             # or "bpp"
print(fit)                                # cole-davidson fit of 200 points: R1_0_per_s = ..., tau_ps = ..., beta = ...
fit.parameters                            # {'R1_0_per_s': (value, uncertainty), 'tau_ps': (...), 'beta': (...)}
fit([0.1, 1.0, 10.0])                     # the model at these Larmor frequencies in MHz
fit.plot()
```

The model is R₁(ν) = R₁,0 [j(ω) + 4 j(2ω)] / (5 j(0)), the like-spin form, with j the BPP or
Cole-Davidson spectral density (section 9.6). Fits weight by the errors where all are known. A parameter
that ends at the bound of its range gives a warning; for example water at 298 K has no dispersion below
1000 MHz, and the Cole-Davidson β runs to its bound.

Correlation times against temperature, and a VFT fit (the selection must hold one term per temperature):

```python
ff = profile.sel(pair="F-F", contribution="inter")
print(ff.correlation_times())             # T/K, tau/ps, error/ps
vft = ff.correlation_times().fit("vft")   # tau = prefactor exp(B / (T - T0)); prefactor in ps, B_K, T0_K
vft.plot()
```

With several groups (H-H of a cation with CH₃, CH₂, PH) select one pair of groups as well:
`profile.sel(pair="H-H", contribution="inter", group="CH3", partner="CH3")`.

Temperature superposition (master curve of ν R₁ against ν a_T):

```python
sup = profile.sel(nucleus="H").superpose(298)   # shift factors a_T = tau(T) / tau(298 K)
print(sup)                                       # T/K, shift
sup.plot()
sup.fit("vft")                                   # VFT law of the shift factors
```

a_T is found from the overlap of ν R₁ of neighbouring temperatures, from the profiles alone. It needs
profiles that overlap over at least half of the field range after the shift.

---

## 7. The checks, their messages, and what to do

Every refusal is a `ValueError` (or a subclass) or a `FileNotFoundError`. The classes
`BoxMismatchError`, `RunGapError`, `NotConvergedError` and `GroupError` can be imported from
`md2nmrdp.profile`. The messages below are copied from the code; `...` stands for your values.

### 7.1 Config

| Message | What to do |
| --- | --- |
| `config: missing ...` / `config: unknown key ...; valid: ...` | Add the key, or correct its spelling. |
| `pairs: 'F-C' is not a pair of nuclei. Write 'H-F'; nuclei: H, F, P` | Use H, F, P only. |
| `correction.inter: 'hf' is not one of hwang-freed, none` | Use one of the listed values. |
| `correction.master_curve: give two or more converged temperatures ...` | List at least two temperatures. |
| `correction.master_curve: [300] not in temperatures [298, 318]` | Use simulated temperatures. |
| `correction.diffusion: yeh-hummer needs correction.viscosity_mPas {T: value}` | Add the viscosity in mPa s per temperature. |
| `fields_MHz: needs 0 < min < max and n >= 2, got ...` | Correct the grid. |
| `estimates: give d_nm: <nm> and D_inter_m2_s: {T: D' in m^2/s} ...` | Correct the format. |

### 7.2 Files, topology and groups

| Message | What to do |
| --- | --- |
| `298 K: no run folder .../298K/nvt` | Create `<root>/<T>K/<run>/` or correct `root`, `runs`, `temperatures`. |
| `no topology (...) in ... with as many atoms as ...` | Put a topology with exactly the atoms of the trajectory into the run folder. |
| `several topology files: ...; keep one` | One topology per type and folder (section 3.4). |
| `residues: no residue TEP (cation) in the topology; found ...` | Correct the residue name in `residues`. |
| `residue ...: no bonds in the topology. Symmetry-equivalent groups need bonds: ...` | Give a topology with bonds (PSF, TPR, ...), or declare `groups` in the config. |
| `declared groups of residue ...: the atoms ... are in no group` / `... are in several groups` / `group ... matches no spin atom` / `group ... mixes the nuclei ...` | Correct the atom-name patterns of `groups`. Patterns are case-sensitive. |
| `groups: ... not in residues (...)` | `groups` is keyed by your residue keys, not by residue names. |
| `frame 0: needs a cubic or orthorhombic box, got ...` / `frame ...: box ... differs from ... (NPT?); needs one constant box` | Simulate NVT in an orthorhombic box (section 4.3). |
| `run nvt at 298 K: no two MSD lags inside msd_fit_ns = ...; set correction.msd_fit_ns inside the first quarter of the run` | Choose a window inside 0 to run/4. |

### 7.3 Profile stage: runs and convergence

**`NotConvergedError`** (the most common):

```
F-F inter (anion-anion) at 253 K: the run covers 8 times d2/D' (needed: 20, target: 100); the integral of the
difference function changes by 11.0 % of tau between t_max/2 and t_max.
Extend the run, set correction.master_curve: [converged temperatures], or set correction.accept_unconverged: [253]
to use it anyway (marked in the result).
```

The check acts on the sum over the groups of each pair of nuclei and residues. A temperature fails when
the run covers less than 20 d²/D', or when the integral of the difference function still changes by
more than 2 % of τ between t_max/2 and t_max. What to do, in order of preference:

1. extend the run (`plan()` says by how much);
2. set `correction.master_curve` (section 7.4): the profile is computed and marked `transferred`;
3. set `correction.accept_unconverged: [T]`: the profile is computed from the data as they are and marked
   `accepted`. Its low-field R₁ is then uncertain by more than the stated error.

A temperature listed in `master_curve` must itself be converged; otherwise the message ends with
`... is in correction.master_curve, which takes converged temperatures only. Remove it there, or set
correction.accept_unconverged: [T].`

**`BoxMismatchError`** (several runs per temperature, chapter 10):
`298 K: box of 'nvt_inter' (6.1854 nm) and 'nvt_long' (6.1764 nm) differ by 0.15 %. Runs of one temperature
must have the same box. Select one run with runs: [...].` Boxes must agree to 0.05 %. Select one run.

**`RunGapError`**: `H-H inter at 253 K: no data between 5 ps (end of 'nvt_short') and 20 ps (start of
'nvt_long').` The time windows of the runs leave a gap. Add the run that covers the gap, or select
the runs that join.

Other messages of `run()`:

| Message | What to do |
| --- | --- |
| `298 K: run nvt is not in the file (runs: ...)` | `runs` of the config must name runs that `compute` (or the converter) wrote. |
| `correction.kww_fit_ps: no fit window for H-H (e.g. H-H: [200, 2000]); or set correction.intra: none` | Give a KWW window for every pair with intramolecular terms (section 9.4). |
| `H-H intra at 298 K: fewer than 4 points in correction.kww_fit_ps [...]` | Widen the window. |
| `298 K: no self-diffusion coefficient of cation in run '...'` | Old data: give D when converting (chapter 10). |
| `correction.viscosity_mPas: no value at 298 K (given: ...)` | Add η at every temperature. |
| `... inter ...->... at 253 K: no row of this pair of groups at the master_curve temperatures` | The master temperatures must hold the same pairs of groups. |

### 7.4 The master curve for unconverged temperatures

The intermolecular difference function is one function of the reduced time u = D't/d² at all
temperatures (tested at 283 to 358 K on an ionic liquid). With

```yaml
correction:
  master_curve: [298, 318, 338, 358]    # converged temperatures (two or more)
```

an unconverged temperature keeps its own difference function up to its t_max and continues with the mean
curve of the master temperatures beyond. Its `converged` column says `transferred`, its provenance says
`TRANSFERRED`, and its error adds the spread of the result over the master temperatures (each used alone).
Intramolecular terms keep their own data. In a leave-one-out test the deviation was up to 5 % in τ;
the stated error is about half of the observed deviation.

### 7.5 Profile calls

| Message | What to do |
| --- | --- |
| `sel: unknown temp; valid: nucleus, temperature, contribution, pair, group, partner` | Use a valid key. |
| `nucleus='F': valid are H` | Use a value that is in the profile. |
| `sel(...): no rate in this selection` | The combination selects no term. |
| `a rate needs one nucleus and one temperature; this selection holds ... Use sel(nucleus=..., temperature=...).` | Select first, then ask for `R1_per_s` or `table`. |
| `GroupError: the inter terms are not resolved by group (2023 tables hold the weighted sum over the groups). ...` | Old tables: select `contribution="intra"`, or run `compute` again. |
| `split='groups': valid are contribution, pair, group, partner` | Use a valid split. |
| `diffusion() needs the whole profile ...` (also `at()`, `with_diffusion()`) | Call it on the profile from `run` or `load`, not on a selection. |
| `correlation_times: one term per temperature needed; ...` | Select one pair of groups and contribution (section 6.7). |
| `model 'vft': valid are bpp, cole-davidson` | Profiles take `bpp`, `cole-davidson`; temperature series take `vft`. |

---

## 8. Experiment and diffusion

All examples **need data**: a profile, and Stelar `.sef` files for `FFC`.

### 8.1 `FFC.load`

```python
from md2nmrdp import FFC

ffc = FFC.load("ffc/")                   # every .sef file of the folder; or one file: FFC.load("ffc/x_1H_298.sef")
print(ffc)                                # FFC: 42 zones, F 298.15 K, H 298.15 K
ffc.nucleus, ffc.temperature_K, ffc.field_MHz, ffc.R1_per_s, ffc.R1_err_per_s, ffc.file
```

- Reads Stelar SpinMaster export files (`.sef`) with the columns `BRLX` (Larmor frequency of the observed
  nucleus, MHz), `R1` and `+-err(R1)` (s⁻¹). A `.sdf` file alone holds the raw decays, not R₁, and is
  refused: export the profile as `.sef` in the Stelar software.
- Nucleus and temperature come from the `.sdf` named in the `File` column of the export, if it lies next
  to it (`NUC`, `TEMP` in °C); else from the name: `<sample>_1H_298.sef` or `298K/<sample>_19F.sef`
  (nuclei `1H`, `19F`, `31P`, temperature in K).
- Where the `.sdf` holds `B0` (T) and `BACQ` (MHz), the reader checks that `BACQ` is the Larmor frequency of
  the nucleus at `B0`; a ¹⁹F file with fields in ¹H MHz is refused. Convert such fields to ¹⁹F MHz
  (multiply by γ_F/γ_H = 0.9413) before loading.

### 8.2 `plot` and `compare`

```python
profile.plot(experiment=ffc).savefig("md_vs_ffc.png")
profile.sel(nucleus="H", temperature=283).plot(experiment=ffc)

cmp = profile.compare(ffc)
print(cmp)                 # the fit statement and the scaling table
cmp.scaling                # nucleus, T/K, scaling, rms/%, rms scaled/%, points, from/MHz, to/MHz
cmp.residuals              # nucleus, T/K, field/MHz, R1_exp/s^-1, R1_MD/s^-1, deviation/%
```

Lines are the simulated total R₁, open circles of equal size the measured R₁ of the same nucleus and
temperature (measured T within 0.5 K of a simulated one). `compare` interpolates R₁ of the simulation
linearly in log ν, log R₁ to the measured fields inside the simulated range, and fits one factor per
nucleus and temperature, R₁,exp = scaling · R₁,MD, by least squares of the relative deviation.
`deviation/%` is 100 (R₁,exp / R₁,MD − 1).

### 8.3 `diffusion`

```python
print(profile.diffusion())
# T/K  pair  group  partner  D'_NMRD/1e-11 m2/s  D'_MSD/1e-11 m2/s  ratio
# 298   H-H    OH2      OH2               429.1              429.1      1
```

For every intermolecular term, R₁ = R₁(0) − s √ω is fitted over the lowest decade of the fields, and D'
follows from the low-frequency limit of the Hwang-Freed spectral density (section 9.3). The grid needs
at least three fields in that decade.

**Read the ratio with care.** With `correction.inter: hwang-freed` the low-frequency part of the profile
*is* the Hwang-Freed model with D' from the MSD. So D'_NMRD reproduces D'_MSD almost by construction
(water: ratio 1.000). The ratio tells you how well a √ω analysis recovers D' in your field range; it is
not an independent measurement of diffusion. An analysis of measured profiles is not implemented.

### 8.4 Measured diffusion: `with_diffusion`

```python
p = profile.with_diffusion({"cation": {298: 4.1e-11}, "anion": {298: 3.5e-11}})   # D per residue key, m^2/s
p.plot(experiment=ffc)
```

Each intermolecular Hwang-Freed term takes D' = D_i + D_j of its two residues, in the model part and on the
time axis of its own difference function (which is a function of u = D't/d²). d and G(0) stay those of
the simulation; intramolecular terms are unchanged. Only temperatures with a D of every residue are kept.
Use it to separate an error of the simulated diffusion from an error of the structure.

### 8.5 Temperatures that were not simulated: `at`

```python
p293 = profile.at(temperature=293)            # needs correction.master_curve in the config
p293.plot(experiment=ffc)
print(p293.corrections().table())             # converged: transferred or interpolated
```

Between the two simulated neighbours: d and the partner density linear in T, ln D' linear in 1/T, and the
master curve of the difference function; intramolecular terms: ln R₁ linear in 1/T. `at` refuses a
simulated temperature and one outside the simulated range.

---

## 9. Method

Sources: **P** = D. Paschek et al., J. Chem. Phys. 160, 074102 (2024) (arXiv:2312.02712 numbering, with
the erratum J. Chem. Phys. 161, 139902 (2024)); **HF** = L.-P. Hwang, J. H. Freed, J. Chem. Phys. 63, 4017
(1975); **M** = E. Mock, master thesis, University of Rostock (2022). Details and checks:
`specs/hwang-freed-correction.md`, `specs/trajectory-stage.md`, `specs/equivalent-groups.md`.

### 9.1 Correlation function and relaxation rate

For an observed spin i and its partners j (P eqs. 3 to 5):

    G(t) = < Σ_j P₂(cos θ_ij(t)) / (r_ij(0)³ r_ij(t)³) >        (m⁻⁶),   G^n(t) = G(t) / G(0)
    J^n(ω) = ∫₀^∞ G^n(t) cos(ωt) dt                              (s)

Like spins, I = 1/2 (P eq. 1):

    R₁ = (2/5) I(I+1) (μ₀/4π)² γ⁴ ħ² G(0) [J^n(ω) + 4 J^n(2ω)]

Unlike spins, I observed, S partner (Solomon 1955; M eqs. 3.8 to 3.11):

    R₁ = (2/15) S(S+1) (μ₀/4π)² γ_I² γ_S² ħ² G(0) [J^n(ω_I − ω_S) + 3 J^n(ω_I) + 6 J^n(ω_I + ω_S)]

γ from IUPAC 2001 (`md2nmrdp.constants`). J^n is evaluated at exactly the frequencies the formulas need;
there is no frequency grid and no interpolation.

### 9.2 The trajectory stage: followed pairs

At each of about 1000 time origins, the pairs with minimum-image distance r < R = min(1.5 nm, L/2) are
taken. Each pair is then followed with the unwrapped displacements of its two atoms, without a new
periodic image during the lag. The structural G(0) adds the uniform liquid beyond R:

    G(0) = G_R(0) + 4π ρ_S / (3 R³),      d = (4π ρ_S / (3 G(0)))^(1/3)          (P eqs. 10 to 13)

ρ_S is the number density of partner spins in other molecules. Errors come from 10 blocks of time
origins. D of each molecule is the slope of the centre-of-mass MSD over 6 inside `msd_fit_ns`.

### 9.3 Intermolecular part: Hwang-Freed model plus difference function

The finite run and box cannot sample the slow t^(−3/2) decay of the intermolecular G(t). Its long-time
part is known: the force-free hard-sphere model of HF. With u = D't/d², ω_u = ω d²/D',
p(x) = 81 + 9x² − 2x⁴ + x⁶:

    G^n_HF(u)   = (54/π) ∫₀^∞ x² e^(−u x²) / p(x) dx                               (P eqs. 15, 16)
    J^n_HF(ω)   = (d²/D') (4/9) (1 + 5z/8 + z²/8) / (1 + z + z²/2 + z³/6 + 4z⁴/81 + z⁵/81 + z⁶/648),  z = √(2ω_u)   (P eq. 21, HF)
    J^n_HF(0)   = τ_HF = (4/9) d²/D'                                                (P eq. 23)
    J^n_HF(ω)  ≈ τ_HF − (√2/6) d³ D'^(−3/2) √ω       for small ω                    (P eq. 24)

For followed pairs that start inside R = λd the model has an exact counterpart G^n_R(u) (derived for this
package; `specs/hwang-freed-correction.md`). The MD data enter only through the difference:

    ΔG^n(t) = G^n_MD(t) − G^n_R(u),        0 ≤ t ≤ t_max = run/4
    J^n(ω)  = J^n_HF(ω) + ∫₀^t_max ΔG^n(t) cos(ωt) dt                               (P eqs. 39, 40)
    τ       = τ_HF + Δτ,   Δτ = ∫₀^t_max ΔG^n dt                                     (P eqs. 33, 34)

ΔG^n decays to zero within about u = 3, so the integral converges inside the run when the run covers
100 d²/D' or more. That is the run-length rule of chapter 4 and the plateau check of chapter 7. Without
the model (`inter: none`) R₁ at low field is 15 to 25 % too low and shows no dispersion below 10 MHz.

D' = D_i + D_j from the MSD of the same box (`diffusion: msd`). With `diffusion: yeh-hummer` the model part
uses D' + 2 k_B T ξ / (6π η L), ξ = 2.837297 (P eq. 31), and the difference keeps D' of the box, as in P.

Unlike pairs (H-F) use the same model with D' = D_i + D_j and d from their own G(0); this is an assumption
of the package (P treats like spins only).

Check (**runs without data**):

```python
from md2nmrdp.hwang_freed import correlation, spectral_density

print(spectral_density(0.0))           # 0.4444... = 4/9 (P eq. 23)
print(correlation(1.0), correlation(10.0))   # 0.08011, 0.002927
```

### 9.4 Intramolecular part: KWW plus difference function

    G^n_KWW(t) = A exp[−(t/τ_K)^β],    fitted to G^n_MD in correction.kww_fit_ps          (P eq. 35)
    τ_KWW      = A τ_K Γ(1/β) / β                                                         (P eq. 38)
    J^n(ω)     = J^n_KWW(ω) + ∫₀^t* [G^n_MD(t) − G^n_KWW(t)] cos(ωt) dt                   (P eqs. 36, 42, 43)

t* is the upper end of the fit window; beyond it the KWW function carries G(t). J^n_KWW is computed
numerically. The window depends on the system: water 1 to 100 ps (P), ionic liquids about 200 to 2000 ps.
Choose it where G^n_MD has decayed to a few per cent and is still above the noise.

### 9.5 Groups and the rate of a nucleus

Each pair of symmetry-equivalent groups (a observed, b partner) is one term with its own G(0), d and
difference function. The rates combine as

    R₁ of group a:            R₁^a = Σ_b R₁^ab
    R₁ of nucleus I:          R₁^I = Σ_a (N_a / N_I) R₁^a

N_a are the spins of group a. A group rate is the initial rate after a non-selective perturbation;
exchange of magnetisation between groups is not modelled.

### 9.6 Models of chapter 6

    BPP:            j(ω) = τ / (1 + ω²τ²)                                   (Bloembergen, Purcell, Pound 1948)
    Cole-Davidson:  j(ω) = sin(β arctan ωτ) / (ω (1 + ω²τ²)^(β/2))          (Davidson, Cole 1951)
    profile:        R₁(ν) = R₁,0 [j(ω) + 4 j(2ω)] / (5 j(0)),   ω = 2πν
    VFT:            y(T) = prefactor · exp(B / (T − T₀))                    (M eq. 3.3)
    superposition:  R₁(ν, T) = a_T R₁(ν a_T, T_ref)                         (M eqs. 4.1, 4.2)

---

## 10. Old data: text tables and time regimes

The 2023 workflow (MDorado) wrote G(t) as text tables, from several runs per temperature with different
time steps and lengths (`short`, `inter`, `long`). md2nmrdp reads them once into the same `nmrd.npz` file
that `compute` writes; after that `run()` works as for new data.

### 10.1 What is read

`md2nmrdp.correlation.read_tables(directory, groups, molecules, *, run, temperature_K, box_m, run_s,
diffusion_m2_s)` reads one run folder (time in ps, G in Å⁻⁶):

- `inter_<IS>_<res><res>_<n>_major.dat`: the weighted sum over the observed groups of reference molecule n,
  minimum image at every frame; each reference molecule becomes one block. The inter terms are therefore
  not resolved by group (`GroupError` for a group split of the inter part).
- `intra_<IS>_<res>_<atom>_total.dat`: one observed group, named by one of its atoms.
- `<IS>` are the two nuclei (`HH`, `HF`, ...); `<res>` are the **first three letters of your residue keys**
  (`cat` for `cation`, `ani` for `anion`): name the keys so that they match the files.
- Box length (m), run length (s) and D of each residue (m² s⁻¹) are not in the tables; you give them.

### 10.2 A converter

`tests/convert_p222h_ntf2.py` is the converter of the test system. The general form (**needs data**:
a topology with bonds, the table folders, box, run length and D per temperature):

```python
from pathlib import Path

import MDAnalysis as mda

from md2nmrdp.correlation import read_tables, save
from md2nmrdp.system import equivalent_groups

root = Path("data")                                   # root of nmrd.yaml
residues = {"cation": "TEP", "anion": "NTF2"}         # as in nmrd.yaml
u = mda.Universe("forcefield/liquid.psf")             # topology with bonds

groups, molecules = {}, {}                            # group -> (residue key, nucleus, atom names); key -> count
for key, resname in residues.items():
    res = u.select_atoms(f"resname {resname}").residues
    molecules[key] = len(res)
    for nucleus in ("H", "F", "P"):
        for name, index in equivalent_groups(res[0].atoms, nuclei=(nucleus,)).items():
            groups[name] = (key, nucleus, tuple(u.atoms[index].names))

if __name__ == "__main__":
    T = 298
    runs = [read_tables(root / f"{T}K" / "dipole_relax" / f"g2_{regime}", groups, molecules,
                        run=f"nvt_{regime}", temperature_K=T,
                        box_m=6.1764e-9,                       # from the trajectory header, m
                        run_s=100e-9,                          # length of this run, s
                        diffusion_m2_s={"cation": 1.2e-11, "anion": 1.5e-11})
            for regime in ("inter", "long")]
    save(root / f"{T}K" / "nmrd.npz", runs)
```

Then name the runs in the config, `runs: [nvt_inter, nvt_long]`, and call `NMRD("nmrd.yaml").run()`.
Take the box from the trajectory of each run, not from an input file: the boxes of the regimes of the test
system differ from their input files and from each other.

### 10.3 How the runs of one temperature are combined

1. Every run is divided by the same structural G(0).
2. Minimum-image tables are multiplied by the box factor s(u) of P (eqs. 26, 27, θ = 2.53) and used up to
   t_tr = L²/(16π D') (erratum of P) or run/4, whichever is shorter.
3. The boxes of all runs must agree to 0.05 % (`BoxMismatchError`; a 0.5 % difference in density changes τ
   by 2 to 10 %). Select one run with `runs: [...]` otherwise.
4. The windows are joined finest run first; where two overlap the finer one wins. A gap raises
   `RunGapError`.
5. The convergence check of chapter 7 applies as for new data.

One run per temperature is the default for new simulations: a finer time step than 0.2 ps changes τ by
less than 0.3 %, and runs in different boxes do not combine.

---

## 11. All public calls

Imports: `from md2nmrdp import NMRD, Profile, FFC`. Units: R₁ in s⁻¹, fields in MHz (Larmor frequency of
the observed nucleus), temperatures in K, D in m² s⁻¹, τ in ps in tables.

| Call | Returns | Section |
| --- | --- | --- |
| `NMRD(config)` | the analysis; checks the config | 3 |
| `NMRD.groups()` | table: residue, group, nucleus, spins, atoms | 4.4 |
| `NMRD.plan()` | table: d²/D', run needed and found, frame spacing, box, status | 4.2 |
| `NMRD.compute(temperature=T)` or `compute(task=i)` | path of `<root>/<T>K/nmrd.npz` | 5 |
| `NMRD.run()` | `Profile` | 6.1 |
| `Profile.sel(nucleus=, temperature=, contribution=, pair=, group=, partner=)` | `Profile` with the selected terms | 6.2 |
| `Profile.field_MHz`, `.R1_per_s`, `.R1_err_per_s` | arrays | 6.2 |
| `Profile.nuclei`, `.temperatures_K`, `.groups_table`, `.terms`, `.provenance` | lists, dicts, text | 6.2, 6.4 |
| `Profile.table(split=None)` | table: field/MHz, parts, total, error | 6.3 |
| `Profile.corrections(**selection).table()` | table of the corrections | 6.4 |
| `Profile.plot(experiment=None)` | matplotlib figure | 6.5, 8.2 |
| `Profile.save(directory)`, `Profile.load(directory)` | – , `Profile` | 6.6 |
| `Profile.fit("bpp" or "cole-davidson")` | `Fit`: `.parameters`, `fit(field_MHz)`, `.plot()` | 6.7 |
| `Profile.correlation_times()` | table T/K, tau/ps, error/ps with `.fit("vft")` | 6.7 |
| `Profile.superpose(T_ref)` | table T/K, shift, with `.plot()`, `.fit("vft")` | 6.7 |
| `Profile.compare(ffc)` | `Comparison`: `.scaling`, `.residuals`, `.fit` | 8.2 |
| `Profile.diffusion()` | table: D'_NMRD, D'_MSD, ratio | 8.3 |
| `Profile.with_diffusion({residue: {T: D}})` | `Profile` | 8.4 |
| `Profile.at(temperature=T)` | `Profile` at a temperature not simulated | 8.5 |
| `FFC.load(path)` | `FFC`: `.nucleus`, `.temperature_K`, `.field_MHz`, `.R1_per_s`, `.R1_err_per_s`, `.file` | 8.1 |

Lower-level calls for scripts (module paths):

| Call | Purpose | Section |
| --- | --- | --- |
| `md2nmrdp.correlation.read_tables(...)`, `save(path, runs)`, `load(path)` | old text tables; the `nmrd.npz` file | 10 |
| `md2nmrdp.system.equivalent_groups(atoms, nuclei, declared)` | groups of one molecule | 4.4, 10.2 |
| `md2nmrdp.hwang_freed.correlation(u, start_radius)`, `spectral_density(w)` | the Hwang-Freed model, reduced units | 9.3 |
| `md2nmrdp.spectral.relaxation_rate(J, observed, partner, field_T)` | R₁ from a spectral density | 9.1 |
| `md2nmrdp.profile.Table` | print a dictionary of columns as a table | 6.3 |
| `md2nmrdp.profile.BoxMismatchError`, `RunGapError`, `NotConvergedError`, `GroupError` | refusals to catch | 7 |
