# Trajectory stage: from positions to G(t), G(0) and MSD

Status: design of 2026-12-21 for work package WP2 of `PLAN.md`. Not implemented yet.
It replaces the port of MDorado's `dipol_relax`. Reasons and numbers:
`docs/notes/2026-12-21-findings.md` (C1 to C6, B3).

## What the stage computes

For one pair type (observed spin I, partner spin S) and one contribution (inter or intra):

```
G(t) = (1/N_I) < Σ_i Σ_j  P2(cos θ_ij(t)) / ( r_ij(0)³ r_ij(t)³ ) >        in m⁻⁶
```

- `r_ij(0)` is the vector from spin i to spin j at a time origin, `r_ij(t)` the same vector after
  the lag t, `θ_ij(t)` the angle between the two.
- The average is over time origins. The sum over i is over all observed spins (all molecules).
- Inter: j is in another molecule. Intra: j is in the same molecule.
- `G(0) = <Σ_j r_ij⁻⁶>` is the lag 0 of the same sum.

This is the correlation function of Paschek 2024 (eq. 4, 5) and of the 0.1 tables, per observed spin.

## The estimator

Three rules give the estimator. Each removes one defect of the 0.1 route.

1. **Image choice at the time origin only.** At each origin, take all pairs (i, j) with
   `r_min ≤ |r_ij| < r_max`, where `r_ij` is the minimum-image vector. `r_max ≤ L/2`.
2. **No new image during the lag.** After the lag, the pair vector is
   `r_ij(t) = r_ij(0) + Δx_j(t) − Δx_i(t)`, with the unwrapped displacements Δx of the two atoms.
   A pair keeps its identity. It can separate by more than L/2.
3. **The pairs outside `r_max` come from the model.** For pairs that start inside R and are followed,
   the Hwang-Freed model has an exact function (`hwang_freed.correlation(u, start_radius=R/d)`).
   The later stage adds the rest analytically. This stage only reports `r_max`.

Paschek 2024 (Sec. II) states that unwrapped trajectories lose the short-time behaviour, because
pairs cannot come together again. Rule 1 avoids this: each origin sees all close pairs.
0.1 used the minimum image at each frame. That changes the identity of a pair during the lag and
needs the empirical box factor s(u) and the limit t_tr.

Consequences:

- An FFT over the whole time series is not possible, because the pair list belongs to an origin.
  The stage uses a direct sum over **few origins** (about 1000, evenly spaced) and **few lags**
  (about 20 per decade, log-spaced, as multiples of the frame spacing).
- The cost is `origins × lags × pairs`. Measured: 90 ns per pair and lag in numpy on one core.
- All molecules are reference molecules. The reference residues of 0.1 are not necessary.

## Steps

### 1. `extract(universe, selection, path)`

Read the trajectory once, in order. Write the **unwrapped** positions of the selected atoms as one
`float32` array `[frame, atom, 3]` in Å to `path` (`.npy`, opened later with `mmap_mode="r"`), on the
scratch disk of the job. Write next to it: box length, frame spacing in ps, atom names, residue
index of each atom, and the centre of mass of each residue per frame (for the MSD).

- Unwrap: `shift += −L · rint((x − x_previous)/L)` per atom and axis, added to all later frames.
  Valid when no atom moves more than L/2 between two frames.
- Refuse: a box that is not cubic or orthorhombic, a box that changes during the run (NPT), and
  trajectories without a box.
- A trajectory that is already unwrapped passes unchanged.

### 2. `dipolar_correlation(positions_A, box_A, i, j, lags, origins, r_max_A, r_min_A=0.0, same_molecule=None)`

- `i`, `j`: atom indices of the observed and the partner spins. `same_molecule`: residue index per
  atom. Inter excludes pairs with equal residue index. Intra keeps only these pairs and needs no
  image and no cut-off.
- At each origin: pair search with `MDAnalysis.lib.distances.capped_distance` (periodic box), then the
  minimum-image vector `r0`. Like spins: each pair once, counted for both spins.
- At each lag: `rt` from rule 2, then the sum of `(1.5 c² − 0.5 r0² rt²) / (r0⁵ rt⁵)` with `c = r0·rt`.
- Shells: optional edges in `r0`. The result has one G(t) per shell. The sum over the shells is the
  total. The shells show that the cut-off is converged (the outer shells follow the model).
- Errors: the origins are grouped in 10 blocks along the trajectory. The result holds the block
  values. The standard error is the scatter of the block means.
- Memory: chunks of pairs when one origin has more than about 5 million pairs.
- Result: lags in ps, `G[shell, block, lag]` in Å⁻⁶, `r_max_A`, the number of observed spins and the
  number density of the partner spins.

Symmetry-equivalent groups ([equivalent-groups.md](equivalent-groups.md)): the caller runs this
function once for each pair of groups, with `i` and `j` as the atoms of the two groups. The function
does not know groups. The pair sum is symmetric: the reverse direction (partner observed) is the
same result times N_i/N_j, also for unlike nuclei (H-F and F-H). It is not computed again.

### 3. G(0), d and the long-range part

`G(0) = G_R(0) + 4πρ_S / (3 r_max³)`: the lag-0 sum inside `r_max`, plus the uniform liquid beyond it.
`d = (4πρ_S / (3 G(0)))^(1/3)`. A separate g(r) is not necessary for the method. A g(r) for plots is
a histogram of `r0` in the same loop.

### 4. `msd(positions_A, lags, origins)`

Mean square displacement of the centres of mass on the same log lags, with block errors. The
self-diffusion coefficient is the slope over a declared window. It carries the box length, because
the value depends on the box (Yeh and Hummer).

### 5. The file of one temperature

One `.npz` per temperature: `t_s`, `g_m6[pair, block, time]`, `g0_m6`, `shell edges`, `box_m`,
`run_s`, `frame_spacing_s`, `msd_m2`, `diffusion_m2_s` with error, pair names, estimator `followed`,
`r_max_m`, number of origins, and the package version. Units are SI in the file.

## Tests (synthetic, with closed forms)

1. Pair search with image choice against a brute-force search (200 random points).
2. Unwrap: ideal random walkers, written with wrapped positions, give `MSD = 6Dt`.
3. Ideal gas, shell `[a, R]`, lag 0: `G(0) = (4πρ/3)(a⁻³ − R⁻³)`.
4. Rigid rotation of a pair by the angle θ: `G(t)/G(0) = P₂(cos θ)`.
5. Ideal random walkers (no interaction), shell `[a, R]`, followed pairs, relative diffusion `D' = 2D`:

   ```
   G^n(t) = ∫₀^∞ k² exp(−D' k² t) F(k) dk / [ (π/2)(a⁻³ − R⁻³) ],   F(k) = j₁(ka)/(ka) − j₁(kR)/(kR)
   ```

   Derivation: the Fourier transform of `r⁻³ Y₂m` on the shell is `−4π Y₂m(k) F(k)`, the propagator of
   free relative diffusion is `exp(−D'k²t)`, and Parseval gives the normalisation. Only the start of a
   followed pair lies in the shell; its end may be anywhere (r > 0), whose transform is the constant `F = 1/3`.
   Hence one factor `F(k)`, not `F(k)²` (corrected in WP2: walkers give 0.941 ± 0.026 at u = 0.069, this form
   0.933, the `F²` form 0.566).
6. Block errors against the scatter of independent repetitions.

On a real trajectory (WP8): G(t) of the new estimator agrees with the stored MDorado tables at lags
below 100 ps, where the image choice has no effect.

## Simulation output that fits this stage

- One NVT run per temperature, box = mean box of the NPT run.
- Frames every 0.2 ps (general rule: 1/25 of the shortest correlation time of interest).
- Only the NMR nuclei and what the centre of mass needs. Unwrapped positions if the engine can write
  them. Then `extract` is a copy.
- Run length 100 to 250 times d²/D' of the slowest pair.

## Not in this stage

- A compiled kernel, a GPU path, an own scheduler. The Slurm array over temperatures is enough.
- Triclinic boxes, NPT trajectories.
- Cross-correlations between different pairs. They do not enter R₁ of the total magnetisation.
