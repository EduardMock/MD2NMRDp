# API usage examples (target, md2nmrdp 1.0)

Status: target API of `PLAN.md`; none of it exists yet. These examples are the
acceptance test of the design: each must run as written once its work package is done, and each
becomes a test or a cell of the example notebook. Physics in
[hwang-freed-correction.md](hwang-freed-correction.md), groups in
[equivalent-groups.md](equivalent-groups.md).

Rules they follow: three imports, one config, no units or file names at a call site, names carry
their unit, strings a chemist would say. A wrong string raises an error that lists the valid ones.

## 1. The config

```yaml
# nmrd.yaml
root:         /data/my_liquid            # <root>/<T>K/<run>/ holds the trajectories
system:       my_liquid
residues:     {cation: TEP, anion: NTF2}
pairs:        ["H-H", "H-F", "F-F", "F-H", "P-H"]
temperatures: [283, 298, 318, 338, 358]
runs:         [nvt]                      # one run per temperature. Old data: [nvt_inter, nvt_long]
fields_MHz:   {min: 0.01, max: 400, n: 200}

correction:
  inter:      hwang-freed                # or: none
  intra:      kww                        # or: none
  diffusion:  msd                        # D' of the same box. Or: yeh-hummer (needs viscosity_mPas)
  msd_fit_ns: [1, 10]
  kww_fit_ps: {H-H: [200, 2000], F-F: [200, 2000], P-H: [200, 2000]}
  master_curve: [318, 338, 358]          # optional: these temperatures define the difference
                                         # function for temperatures that are not converged
```

Symmetry-equivalent groups need no entry: the library finds them (section 6).

## 2. From trajectory to profile

```python
from md2nmrdp import NMRD, Profile, FFC

nmrd = NMRD("nmrd.yaml")

# Before the simulation (seconds): how long, how often, which box
print(nmrd.plan())
#  T/K  d2/D' / ns   run needed / ns   run found / ns   frames every / ps   box / nm   status
#  298     1.07        110 to 270          100                0.2            6.176     short by 10 %
#  253    11.9        1200 to 3000         100                2.4            6.104     use master_curve

# Stage 1, on the cluster: G(t), G(0) and MSD of one temperature -> one file
nmrd.compute(temperature=298)

# Stage 2 (seconds): every temperature, pair and field of the config
profile = nmrd.run()                     # refuses what is not converged, and says why
profile.plot()
profile.save("results/")
```

Stage 1 as a Slurm array script (one task per temperature):

```python
"""Compute G(t), G(0) and MSD of one temperature.   sbatch --array=0-4 01_g2.slurm"""
import sys
from md2nmrdp import NMRD

NMRD("nmrd.yaml").compute(task=int(sys.argv[1]))
```

## 3. Reading results

```python
profile = Profile.load("results/")

profile.nuclei                       # ['H', 'F', 'P']
profile.groups                       # {'PH': 1, 'CH2': 6, 'CH3': 9, 'P': 1, 'CF3': 6}  spins per molecule
profile.temperatures_K               # [283, 298, ...]

h = profile.sel(nucleus="H", temperature=298)
h.field_MHz                          # Larmor frequency of the selected nucleus
h.R1_per_s                           # total R1(field)
h.sel(contribution="inter").R1_per_s
h.sel(pair="H-F").R1_per_s
h.R1_low_field_per_s                 # extreme-narrowing limit, from tau_G
h.table()                            # field and total, with units
h.table(split="contribution")        # field, intra, inter, total
h.to_csv("R1_H_298K.csv")
```

`split` works the same in `table` and `plot`. The parts of a split add up to what was selected.

| `split=` | Parts |
| --- | --- |
| `"contribution"` | intra, inter |
| `"pair"` | H-H, H-F, ... |
| `"group"` | the observed groups (which spins relax), weighted by their number |
| `"partner"` | the partner groups (which spins cause the relaxation) |

## 4. Plots

```python
profile.plot()                                        # all nuclei, all temperatures
profile.plot(nucleus="F", temperature=298, split="contribution")
profile.plot(nucleus="H", temperature=298, split="group")
profile.plot(nucleus="H", x="sqrt_frequency")         # the √ω representation
profile.correlation.plot(pair="F-F", temperature=298) # G(t): MD, model, difference
profile.spectral_density.plot(pair="F-F", temperature=298)
```

## 5. The correction, inspected

```python
c = profile.correction(pair="F-F", temperature=298)   # inter by default

c.model                      # 'hwang-freed'
c.d_nm                       # distance of closest approach
c.D_inter_m2_s               # D' = D_i + D_j
c.t_trusted_ns               # t_tr (minimum-image tables)
c.t_max_ns                   # where the difference function was cut
c.tau_model_ps, c.delta_tau_ps, c.tau_ps
c.eccentricity               # f_ecc
c.d_effective_nm             # d * f_ecc, to compare with d from fitting FFC data
c.converged                  # the integral of the difference function reached its plateau
c.plot()                     # G_MD, G_HF, difference, t_tr marked

k = profile.correction(pair="F-F", temperature=298, contribution="intra")
k.model, k.A, k.tau_K_ps, k.beta, k.tau_ps
```

All pairs and temperatures at once:

```python
profile.corrections().table()
# pair  T/K  d/nm  D'/1e-11 m2/s  t_tr/ns  tau_HF/ps  dtau/ps  tau/ps  error/ps  f_ecc  run/(d2/D')  converged
profile.corrections(pair="F-F").table()
```

## 6. Symmetry-equivalent groups

The library finds the groups from the bonds of the topology (RDKit, canonical atom ranks without
tie breaking). Nothing to declare.

```python
nmrd = NMRD("nmrd.yaml")
print(nmrd.groups())
#  residue  group  nucleus  spins  atoms
#  cation   PH     H        1      HP1
#  cation   CH2    H        6      HX1 ... HX6
#  cation   CH3    H        9      HC1 ... HC9
#  cation   P      P        1      P31
#  anion    CF3    F        6      F1 ... F6
```

Split a profile between the groups:

```python
h = profile.sel(nucleus="H", temperature=298)

h.table(split="group")       # share of each observed group in R1 of the protons
#  field/MHz   PH     CH2    CH3    total
h.table(split="partner")     # share that each partner group causes
#  field/MHz   PH     CH2    CH3    P     CF3    total
h.plot(split="group")
```

One group as a profile of its own (what a resolved line shows):

```python
ch3 = profile.sel(group="CH3", temperature=298)
ch3.R1_per_s                                   # rate of the methyl protons
ch3.table(split="partner")                     # what relaxes the methyl protons
ch3.sel(partner="CF3", contribution="inter").R1_per_s
```

Rule: `sel(group=...)` gives the rate of these spins. `split="group"` gives the shares of the groups
in the rate of the nucleus (group rate times its fraction of the spins). The shares add up to the total.

Own names, or groups that the user wants merged (atom-name patterns, per residue):

```yaml
groups:
  cation: {PH: HP*, ethyl: [HX*, HC*]}
```

What the library refuses:

```python
NMRD("nmrd.yaml").groups()
# TopologyError: residue TEP has no bonds in my_liquid.gro. Symmetry-equivalent groups need bonds.
#   Give a topology with bonds (PSF, TPR, ...) or declare groups: by atom name.
# GroupError: groups of cation do not cover the H atoms HC7, HC8, HC9.
profile.table(split="group")
# GroupError: the inter tables of run 'nvt_inter' are not resolved by group (written by MDorado as
#   weighted sum). Select contribution="intra", or run compute again.
```

## 7. With and without the correction

```python
raw = NMRD("nmrd.yaml", correction=None).run()        # plain transform of the MD data
profile.plot(nucleus="F", temperature=298, compare=raw)
(profile - raw).sel(nucleus="F", temperature=298).plot()
```

## 8. Old data: several runs per temperature

```python
g = profile.correlation.sel(pair="H-H", temperature=318, contribution="inter")

g.runs                       # ['nvt_inter', 'nvt_long']
g.windows_ps                 # {'nvt_inter': (0.2, 800), 'nvt_long': (800, 4700)}
g.overlap_mismatch           # relative difference where two runs overlap
g.plot(runs=True)            # each run in its colour, stitched curve on top

NMRD("nmrd.yaml", runs=["nvt_long"]).run()            # one run only
```

What the library refuses:

```python
NMRD("nmrd.yaml").run()
# BoxMismatchError: 298 K: box of 'nvt_inter' (6.1854 nm) and 'nvt_long' (6.1764 nm) differ by
#   0.14 %. Runs of one temperature must have the same box. Select one run with runs: [...].
# RunGapError: H-H inter at 253 K: no data between 5 ps (end of 'nvt_short') and
#   20 ps (start of 'nvt_long').
# NotConvergedError: F-F inter at 253 K: the run covers 8 times d2/D' (needed: 20, target: 100).
#   The integral of the difference function changes by 11 % between t_max/2 and t_max.
#   Use correction.master_curve, extend the run, or set correction.accept_unconverged: [253].
```

## 9. Experiment

```python
ffc = FFC.load("ffc/")                                 # .sef and .sdf files, nucleus and T from the names

profile.plot(experiment=ffc)
cmp = profile.compare(ffc)
cmp.scaling                   # one factor for all temperatures
cmp.residuals.plot()
cmp.sel(nucleus="F", temperature=298).rms_percent

profile.plot(experiment=ffc, scale=True)               # experiment scaled by cmp.scaling
```

## 10. Diffusion

```python
D = profile.diffusion()       # from the √ω slope of the inter part, next to MSD
D.table()
# T/K  ion     D_NMRD/1e-11 m2/s  D_MSD/1e-11 m2/s  ratio
D.plot()                      # Arrhenius plot, both sources
ffc.diffusion(nucleus="F")    # the same low-frequency analysis on measured data
```

## 11. Temperatures that were not simulated, models

```python
profile.at(temperature=293).plot(experiment=ffc)       # master curve of the difference function
profile.with_diffusion(ffc).plot(experiment=ffc)       # the same liquid with the measured D

fit = profile.sel(nucleus="H", temperature=298).fit("cole-davidson")
fit.parameters                # {'tau_ps': (812, 14), 'beta': (0.41, 0.01)}  value, uncertainty
fit.plot()
profile.correlation_times().fit("vft").plot()
```

## 12. One liquid after another

```python
for name in ["liquid_a", "liquid_b", "liquid_c"]:
    NMRD(f"{name}.yaml").run().save(f"results/{name}/")

a, b = Profile.load("results/liquid_a/"), Profile.load("results/liquid_b/")
a.plot(nucleus="H", temperature=298, compare=b)
```

## 13. Provenance

```python
h = profile.sel(nucleus="H", temperature=298, pair="H-F")
h.provenance
# pair H-F inter | run nvt, 250 ns, box 6.176 nm | estimator followed, R = 2.0 nm, 1000 origins |
# G(0) from the pair sum at lag 0 + tail, d = 0.229 nm | model hwang-freed, D' from MSD 1-10 ns |
# t_max 62 ns, 233 times d2/D', converged | groups from RDKit | md2nmrdp 1.0.0, config sha 3f2a...
```

## What the old code needed for example 2

About 150 notebook lines: `find_filepaths` and `convert_files` per regime, `calc_sdf`,
`calc_spin_density` with a hand-written `n_spin_dict`, a second pattern dictionary for g(r),
`calc_doac`, three `calc_Dprofile` calls with hand-built interaction lists, and results read
from attributes such as `R1iF[298]['inter_FF_aniani']`. The equivalent groups were a hand-written
list of representative atoms with their weights.

## 14. As implemented in WP6 (2026-12-21)

```python
nmrd = NMRD("nmrd.yaml")
nmrd.compute(temperature=298)        # or task=0 (index into temperatures); writes <root>/298K/nmrd.npz
profile = nmrd.run()

h = profile.sel(nucleus="H", temperature=298)
h.R1_per_s, h.R1_err_per_s           # rate and its standard error from the blocks, s^-1
h.field_MHz                          # Larmor frequency of the selected nucleus: fields_MHz of the config are
                                     # the Larmor frequency of each nucleus (decision 5), not 1H MHz
h.table(split="group")               # also "partner", "contribution", "pair"; columns field/MHz, parts, total, error
h.provenance                         # one line per term: pair, runs and windows, box, estimator, R, G(0), model, t_max
profile.corrections(pair="F-F").table()   # T/K, pair, group, partner, contribution, model, converged, d/nm,
                                          # D'/1e-11 m2/s, D'model (Yeh-Hummer), t_tr, tau_model, dtau, tau, error,
                                          # run/(d2/D'), A, tau_K, beta (KWW), t_max, f_ecc
```

The refusals of section 8 are `BoxMismatchError`, `RunGapError`, `NotConvergedError` and `GroupError`
(all `ValueError`), importable from `md2nmrdp.profile`.

## 15. As implemented in WP9 (2026-12-21): `plan()`

```python
print(NMRD("nmrd.yaml").plan())      # test system, runs: [nvt_inter]
#  T/K  d2/D' / ns  run needed / ns  run found / ns  frames every / ps  box / nm            status
#  253       12.34     1200 to 3100              50                0.2       6.1  use master_curve
#  298       1.069       110 to 270              50                0.2     6.185     short by 53 %
#  358      0.2352         24 to 59              50                0.2     6.284                ok
```

Rule: the run should cover 100 to 250 times d²/D' (finding A7; `TARGET_RUN`). Status: `ok` from 100 times,
`short by x %` (short of 100 times) from 20 times, `use master_curve` below 20 times (where `run` refuses),
`no run`, or `give estimates...` naming the missing key. d²/D' is that of the inter pair of the config with the
largest d²/D'. Sources: `<root>/<T>K/nmrd.npz` (d from G(0), D' from the MSD, run, frame spacing, box), else the
trajectory headers of `<root>/<T>K/<run>/` (run, frame spacing, box) and, before any file exists, the estimates:

```yaml
estimates:                         # optional, used by plan() only
  d_nm: 0.3                        # distance of closest approach
  D_inter_m2_s: {253: 1.0e-12, 298: 1.2e-11}   # D' = D_i + D_j per temperature
```

## 16. As implemented in WP10 (2026-12-21): experiment, figure, diffusion

```python
ffc = FFC.load("ffc/")               # every .sef of the folder, or one .sef file
#  nucleus and T from the .sdf named in the File column of the .sef, if it lies next to it (NUC, TEMP in deg C),
#  else from the names: <sample>_1H_298.sef or 298K/<sample>_19F.sef. BRLX = Larmor frequency of the observed
#  nucleus in MHz (checked against B0 and BACQ of the .sdf). A .sdf alone (raw decays, no R1) is refused.
ffc.nucleus, ffc.temperature_K, ffc.field_MHz, ffc.R1_per_s, ffc.R1_err_per_s, ffc.file   # one entry per zone

profile.plot(experiment=ffc)         # one panel per nucleus on its own Larmor axis; lines MD, open circles FFC
profile.sel(nucleus="H", temperature=283).plot(experiment=ffc).savefig("H_283K.png")

cmp = profile.compare(ffc)           # nuclei and temperatures of both (measured T within 0.5 K)
cmp.scaling                          # nucleus, T/K, scaling, rms/%, rms scaled/%, points, from/MHz, to/MHz
cmp.residuals                        # nucleus, T/K, field/MHz, R1_exp, R1_MD, deviation/%
cmp.fit                              # R1_exp = scaling R1_MD per nucleus and temperature, least squares of the
                                     # relative deviation, R1_MD interpolated in log-log

profile.diffusion()                  # T/K, pair, group, partner, D'_NMRD, D'_MSD (1e-11 m2/s), ratio
```

Differences from section 9 and 10: one scaling factor per nucleus and temperature (not one for all temperatures);
`scale=True`, `cmp.residuals.plot()`, `cmp.sel(...)`, `D.plot()` and `ffc.diffusion(...)` are not implemented.
`diffusion()` returns the table itself and gives D' = D_i + D_j per inter term (not D per ion).

## 17. As implemented in WP13 (2026-12-21): models, fits, temperature superposition

```python
h = profile.sel(nucleus="H", temperature=298)
fit = h.fit("cole-davidson")         # or "bpp"; R1 = R1_0 [j(w) + 4 j(2w)] / (5 j(0)), the like-spin form
fit.parameters                       # {'R1_0_per_s': (1.7, 0.01), 'tau_ps': (812, 14), 'beta': (0.41, 0.01)}  value, uncertainty
fit(field_MHz)                       # the model on other fields
fit.plot()

profile.sel(pair="F-F", contribution="inter").correlation_times()   # T/K, tau/ps, error/ps (one term per T)
profile.sel(pair="F-F", contribution="inter").correlation_times().fit("vft").plot()
#  vft: prefactor exp(B/(T - T0)); parameters prefactor (unit of the column), B_K, T0_K

sup = profile.sel(nucleus="H").superpose(298)     # shift factors a_T = tau(T) / tau(298), from the profiles alone
sup                                  # T/K, shift
sup.plot()                           # master curve: nu R1 against nu a_T
sup.fit("vft")                       # B and T0 of the shift factors
```

Fits weight by the block errors where all are known, else by the relative deviation; a parameter that ends at
the bound of its range (e.g. beta = 1) gives a warning. Differences from section 11: `fit.parameters` also holds
R1_0_per_s; `superpose` is new (CLAUDE.md, `Profile.superpose(T_ref)`). The 2023 code took a_T from a VFT law of the
viscosity (an external file); 1.0 finds a_T from the overlap of nu R1 of neighbouring temperatures.

## 18. As implemented in WP12 (2026-12-21): master curve, temperatures not simulated, measured diffusion

```yaml
correction:
  master_curve: [298, 318, 338, 358]   # two or more converged temperatures (or in accept_unconverged)
```

```python
profile = nmrd.run()                 # an unconverged temperature is no longer refused: its inter difference function
                                     # continues beyond its own data with the master curve in u = D't/d^2
profile.corrections(temperature=253).table()     # converged: transferred; error/ps includes the spread
profile.sel(nucleus="H", temperature=253).R1_err_per_s

profile.at(temperature=293)          # not simulated: d, rho linear in T, ln D' linear in 1/T between the
                                     # neighbours, master curve for the inter part; intra: ln R1 linear in 1/T
profile.with_diffusion({"cation": {298: 4.1e-11}, "anion": {298: 3.5e-11}})   # measured D per residue, m^2/s
```

Rules: a temperature in `master_curve` that does not pass the checks is refused unless it is also in
`accept_unconverged`; an unconverged temperature in `accept_unconverged` keeps its own data (no transfer). The
transferred error adds, to the block error, the standard deviation of the result over the master temperatures, each
curve used alone. `at` refuses a simulated temperature and one outside the simulated range. Differences from
section 11: `with_diffusion` takes `{residue: {T: D in m^2/s}}`, not an `FFC` (`FFC` holds no diffusion
coefficients); it keeps the temperatures with a D of every residue, and each term keeps its relative error.
