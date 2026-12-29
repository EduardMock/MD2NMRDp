# Hwang-Freed / KWW correction: implementation spec

Status: to implement (PLAN.md WP1 for the functions, WP6 for the assembly). Sources and keys in
[literature.md](literature.md). P = `Paschek_2024` (arXiv v2 numbering, with its erratum),
T = `Tony_2026`, S = its SI, M = `Mock_thesis`. The integrals marked ✔ were checked numerically on
2026-12-21. "Job" = Slurm job 282395, numbers in
`docs/notes/2026-12-21-findings.md` (A1 to C6).

## Idea

MD gives the dipolar correlation function only up to the length of the run and distorted at
long times by the finite box. Its long-time part is known analytically. So each normalised
correlation function is split into a model that is exact at long times and a difference that
decays to zero inside the simulated window:

    G^n_MD(t) = G^n_model(t) + ΔG^n(t)          J^n(ω) = J^n_model(ω) + ΔJ^n(ω)
    ΔJ^n(ω) = ∫_0^t_max ΔG^n(t) cos(ωt) dt      (trapezoid, any ω)          P 39, 40, 42, 43

| Contribution | Model | Parameters, all from the same simulation |
| --- | --- | --- |
| inter | Hwang-Freed (HF), force-free hard spheres | d from the pair sum at lag 0, D' from MSD |
| intra | Kohlrausch-Williams-Watts (KWW) | A_K, τ_K, β_K fitted to G^n_MD in a declared window |

Nothing is fitted to experiment. This is the default path of 1.0, not an option: the plain
transform of G from a periodic box is 15 to 25 % too low at low field and has no dispersion below
10 MHz (Job, A3).

## Conventions

- G(t) = ⟨Σ_j r_ij⁻³(0) r_ij⁻³(t) P₂[cos θ_ij(t)]⟩, G^n = G/G(0) (P 3, 4).
- J^n(ω) = ∫_0^∞ G^n(t) cos(ωt) dt, in seconds; ω in rad s⁻¹. The factor 2/5 of P 2 is kept in
  the prefactor, not in J^n.
- Like spins (P 1, 44, 45; M 3.11 with B = 2/5):
  R₁ = (2/5) I(I+1) (μ₀/4π)² γ⁴ ħ² · G(0) · [J^n(ω) + 4 J^n(2ω)]
- Unlike spins I observed, S partner (M 3.8 to 3.11 with B = 2/15):
  R₁ = (2/15) S(S+1) (μ₀/4π)² γ_I² γ_S² ħ² · G(0) · [J^n(ω_I − ω_S) + 3 J^n(ω_I) + 6 J^n(ω_I + ω_S)]
- **G(0) comes from the structure, never from the first point of a short run**:
  - inter: G(0) = ρ_S · 4π/(3 d³), ρ_S number density of partner spins (P 10 to 12, M 3.16);
  - intra: G(0) = ⟨Σ_j r_ij⁻⁶⟩ from the distance histogram, partners counted (M 3.12 to 3.14).
  Measured (Job, A5): the structural value agrees with G_MD(0) of runs of 50 and 100 ns to 0.98 to
  1.03. A run of 0.1 ns gives 0.86 to 1.22. 0.1 normalises each regime by its maximum; that is a defect.
- Several symmetry-equivalent groups of one nucleus: each pair of groups is treated like a pair of
  nuclei. Rules for the sum: [equivalent-groups.md](equivalent-groups.md).

## Structure input

- I_αβ = 4π ∫_0^{R_c} r⁻⁶ g_αβ(r) r² dr + 4π/(3 R_c³), d_αβ = (4π / (3 I_αβ))^(1/3)
  (P 11 to 13, S 13, S 15). R_c is where g(r) ends, L/2 at most (then the second term is
  32π/(3L³)). The second term is the long-range correction; always applied and recorded.
- 1.0 takes the first term from the trajectory stage: ρ_S I = G_R(0) + 4πρ_S/(3R³), where G_R(0)
  is the pair sum at lag 0 inside the cut-off R. No separate g(r) step
  ([trajectory-stage.md](trajectory-stage.md)). Old tables use the stored d.
- Intra: ⟨r⁻⁶⟩ = ∫ r⁻⁶ P(r) dr per distinct spin pair class (S 17), and the classes add with
  their number of partners per spin, e.g. G_intra = 2 G_short + 3 G_long for the F of [NTf2]
  (S 16). Each class keeps its own KWW fit.
- Thesis eq. 3.19 prints I = (4π/3) d³; the correct relation is I = 4π/(3 d³) (P 12).

## Diffusion input

- D_E from the slope of the centre-of-mass MSD in a declared window (P 30, T 9).
- Inter-diffusion coefficient of the pair: D' = D_i + D_j (2 D_E for like ions, D_cation +
  D_anion for a cation-anion pair).
- Finite-size correction D₀ = D_E + k_B T ζ/(6πηL), ζ = 2.837297 (P 31). Needs the viscosity η.
- Rule of P (caption of Table I): ΔG^n is built with D' from D_E of the same box,
  D₀ replaces D_E only in J^n_HF and τ_G,HF. T ignores the size effect (L/(2d) ≈ 15).
- **Default of 1.0** (PLAN decision 7): D' of the same box in both parts (`diffusion: msd`).
  `diffusion: yeh-hummer` gives the rule of P. The corrections table reports both results.
- Measured on the test system (Job, A10, A11): the correction adds 9 to 10 % to D'. Then τ_G falls
  by 3 % and the low-field slope by 13 %. Up to t_tr the box-corrected MD function of H-H follows
  the model with D' of the box (ratio 0.98 to 1.04 at u = 2 to 4) and not with the corrected D'
  (1.10 to 1.16). Which D' is correct at which distance is open (hypothesis R2 in
  `docs/ideas-rated.md`).

## Hwang-Freed model (inter)

Reduced time u = D' t / d², reduced frequency ω_u = ω d² / D', polynomial
p(x) = 81 + 9x² − 2x⁴ + x⁶.

    G^n_HF(u)   = (54/π) ∫_0^∞ x² e^(−u x²) / p(x) dx                         P 15, 16 ✔
    J^n_HF(ω_u) = (54/π) (d²/D') ∫_0^∞ dx / [ p(x) (1 + ω_u²/x⁴) ]            P 21 ✔
    J^n_HF(0)   = τ_G,HF = (4/9) d²/D'                                         P 23 ✔
    J^n_HF(ω_u) ≈ τ_G,HF − (√2/6) (d²/D') √ω_u          for ω_u → 0            P 24 ✔
    G^n_HF(u)   ≈ 1 − 9u (u → 0),   1/(6 √π u^(3/2)) (u → ∞)                   P 17, 18 ✔

Both integrals are evaluated by quadrature; the limits above are the unit tests. Verified scratch
code: `hf.py` in `4_phosphor_alkyl_il/docs/notes/2026-12-21_hf_check/` (midpoint rule in x for G,
trapezoid in ln x for J). The 0.1 draft `bnp_correction_g2` is P 18 alone, spliced in at 1 % of
the array.

The long-time tail does not depend on d: `G(0) G^n_HF → 4πρ_S / (18 √π (D't)^(3/2))`.

## Finite sampling volume: two estimators

MD samples pairs only inside a radius R. What the model must be depends on how the pairs are chosen.
The per-temperature file names the estimator.

### `minimum-image` (0.1 tables, MDorado)

The pair vector is the minimum image at each frame, R = L/2. G^n_MD falls below HF at long times.
Correction of P:

    x_P = θ d / R,  θ = 2.53
    G^n_HF(u, x_P) = ∫_{x_P}^∞ x² e^(−u x²)/p(x) dx / ∫_{x_P}^∞ x²/p(x) dx     P 26
    s(u) = G^n_HF(u, 0) / G^n_HF(u, x_P)                                       P 27
    G^n_MD,corr(t) = G^n_MD(t) · s(u)          for t ≤ t_tr
    t_tr = L²/(16π D') = R²/(4π D')   with R = L/2                             erratum item 1, S 27

P 28, 29 print L²/(32π D'); the erratum states that all published numbers used 16π, and T
uses 16π (checked: Table I of P, 298 K, N = 8192 gives 178 ps ✔). At this t_tr the factor is
s ≈ 1.26 for R/d = 10 to 16 ✔ (1.09 with the printed 32π, which is what "s ≤ 1.1" in P refers
to). Beyond t_tr the MD data are not used. θ is empirical (random-walker simulations of P).

### `followed` (1.0 trajectory stage)

At each time origin the pairs with r₀ < R are taken with the minimum image. Then each pair is
followed with the unwrapped displacements of its two atoms. No new image during the lag.
For this estimator the Hwang-Freed model has an exact function (own derivation of 2026-12-21,
λ = R/d, spherical Bessel functions j, y):

    G^n_R(u) = (54/π) ∫_0^∞ e^(−u x²) x²/p(x) · [ 1 − (x⁴/3) B(x, λx) ] dx
    B(x, X)  = [ y₂'(x) j₁(X) − j₂'(x) y₁(X) ] / X

- Normalised by G(0) of the infinite system: G^n_R(0) = 1 − λ⁻³ ✔. λ → ∞ gives G^n_HF ✔.
- Long-time limit (λ²/(40√π)) u^(−5/2) ✔ (0.01398 at λ = 10, u = 3000; limit 0.01410).
- Origin: eigenfunction expansion of the l = 2 radial diffusion equation with a reflecting wall at
  d. The start distance is restricted to r₀ < R, the end distance is free. So the cut enters one of
  the two overlap integrals. Identity used: x⁸ (j₂'(x)² + y₂'(x)²) = p(x) ✔.
- Check ✔: finite-volume solution of that diffusion equation agrees to 0.04 to 0.08 %
  (λ = 2, 4, 10; u = 0.01 to 50; `check_model.log` of the Job).
- No θ, no s(u), no t_tr. The largest lag is set by the statistics alone.
- Against the empirical factor: `G^n_HF / (G^n_R / (1 − λ⁻³))` and s(u) agree to 0.3 % up to u = 4
  and to about 1.6 % at t_tr (λ = 10 and 16; the scratch value 1.2556 was 0.25 % high, WP1). So θ = 2.53 is confirmed where P fitted it.
- P 25 gives the limit of a cut-off function as λ²/(a u^(5/2)) with a ≈ 23.6 = 40√π/3. The factor 3
  against the result above is not explained. The method does not use P 25.

## Inter: assembling J

    minimum-image:  ΔG^n(t) = G^n_MD(t) s(u) − G^n_HF(u)            0 ≤ t ≤ t_max ≤ t_tr     P 32
    followed:       ΔG^n(t) = G_MD,R(t) / G(0) − G^n_R(u)           0 ≤ t ≤ t_max
                    G(0) = G_MD,R(0) + 4πρ_S/(3R³)
    both:           J^n(ω)  = J^n_HF(ω) + ∫_0^t_max ΔG^n(t) cos(ωt) dt                     P 39, 40
                    τ_G     = τ_G,HF + Δτ_G,   Δτ_G = ∫_0^t_max ΔG^n dt                    P 33, 34

`followed` assumes that the pairs that start outside R follow the model. This is the assumption of
the method for the long-time part. The trajectory stage gives G(t) in shells of r₀: the outer
shells must follow the model, and this is the test of R.

Reported with every inter result: d, D', D source, R, estimator, t_tr, t_max, Δτ_G, τ_G with its
error, run length in units of d²/D', and (T 10, 11)

    f_ecc = (τ_G − Δτ_G) / τ_G = τ_G,HF / τ_G,      d_eff = d · f_ecc

f_ecc > 1 when Δτ_G is negative (T: 1.93 at 323 K, d_eff = 0.521 nm from d = 0.270 nm).
d_eff is what a fit of the HF model to FFC data returns, since R₁,inter(0) ∝ 1/d_eff.
Measured on the test system (Job, A2): H-H 1.60 to 1.63, F-F 1.71 to 1.84, H-F 1.68 to 1.81
between 283 and 358 K.

## Intra: assembling J

    G^n_KWW(t) = A_K exp[−(t/τ_K)^β_K]            fitted in the window [t_fit,min, t_fit,max]   P 35
    τ_G,K = A_K τ_K Γ(1/β_K) / β_K                                                             P 38
    ΔG^n(t) = G^n_MD(t) − G^n_KWW(t)              0 ≤ t ≤ t*                                    P 36
    J^n(ω) = J^n_KWW(ω) + ∫_0^t* ΔG^n(t) cos(ωt) dt                                            P 42, 43

J^n_KWW has no closed form: numerical cosine transform on a log-spaced grid, checked against
τ_G,K at ω = 0. One KWW per intra contribution (T: "short" and "long" F-F, each with its own
⟨r⁻⁶⟩). Fit window and t* are system specific (P: 1 to 100 ps and 5 ps; T: 200 to 2000 ps), so
they are declared per pair in the config; no default. Where the intramolecular G(t) decays to zero
inside the run (test system at 268 K and above), `intra: none` gives the same result.

## Runs, time regimes and convergence

**One run per temperature is the default of 1.0.** Reasons (Job): a time resolution below 0.2 ps
changes τ by 0.3 % at most (A6), and runs of one temperature in boxes that differ by 0.4 to 0.5 % in
density differ by 2 to 10 % in τ_G (A8). The items below hold for old data with several runs
(`short`, `inter`, `long`), which sample the same G(t) with different time step and length.

1. **Common normalisation.** Every run is divided by the structural G(0) above.
2. **Per-run box correction.** s(u) depends only on u and R/d; it is applied to each inter
   run on its own time axis, with R and L of that run.
3. **Equal boxes.** Runs of one temperature whose box lengths differ by more than 0.05 % are refused.
   A config key selects one run instead.
4. **Trusted window.** A run is used from its second sampled point up to `min(t_tr, run/4)`
   (PLAN decision 8). `followed` tables have no t_tr.
5. **Stitching.** Windows are joined on one log-spaced axis, finest run first. Where two
   windows overlap the finer one wins up to its limit; the mismatch in the overlap is reported.
   A gap between windows raises.
6. **Convergence check.** The integral of ΔG^n must reach a plateau: a change of more than 2 %
   between t_max/2 and t_max raises, and a run shorter than 20 times d²/D' raises (the thesis case
   at 253 K). Measured: the plateau is reached at u ≈ 3 when the run covers about 100 times d²/D'
   (A1, A7; T uses 114 to 254). A config key accepts an unconverged result explicitly; it is then
   flagged on every R₁ derived from it.
7. **Frequencies.** J^n(ω) is evaluated directly at every ω the R₁ formulas ask for
   (ω, 2ω, ω_I ± ω_S); no frequency grid, no interpolation.
8. **Master curve** (PLAN WP12). ΔG^n is one function of the reduced time u at 283 to 358 K on the
   test system (A2). So ΔG^n(u) of the converged temperatures, with d and D' of the target
   temperature, gives the profile where the run is too short. Results obtained this way are marked.
   Implemented (WP12): own data up to t_max, mean master curve beyond (inter only; intra keeps its own
   data); error = block error ⊕ standard deviation over the master curves. Leave-one-out on the test system
   (master from the other three of 298 to 358 K): τ_G within 3.5 % from the master curve alone, except H-F at
   298 K (+5.2 %; H-F and F-H, the same normalised function, differ by 4.7 % there); within 3.1 % with own data
   up to 5 d²/D'. The stated error is about half the observed deviation.

## Validation targets

1. The analytic limits marked ✔ above (unit tests, no data needed), and the numbers of
   `check_model.log`: G^n_HF(1) = 0.08011, G^n_HF(10) = 0.002927, J^n_HF(0) D'/d² = 0.444444,
   slope 0.23570, box factor 1.2587 at λ = 10, u = λ²/(4π).
2. **Water, `Paschek_2024`**: the example of FreeDRelax (`R1_R2_comb/example/`): from its
   difference functions and frequency list reproduce its J(ω) and R₁ inter, intra and total at
   273 K and 298 K; Table III of P as a cross-check (R₁,inter(0) = 0.139 s⁻¹, R₁,intra(0) =
   0.176 s⁻¹ at 298 K, N = 8192).
3. **Ionic liquid, `Tony_2026`** (Table S1; D' = 2 D_E,ani): τ_G,HF = (4/9) d²/D' and f_ecc.

   | T/K | L/nm | d_FF/nm | D_E,ani/10⁻¹¹ m² s⁻¹ | t_tr/ns | Δτ_G/ps | τ_G/ps |
   | --- | --- | --- | --- | --- | --- | --- |
   | 263 | 7.9731 | 0.267 | 0.203 | 311.6 | −4264 | 3532 |
   | 283 | 8.0157 | 0.270 | 0.705 | 90.65 | −1091 | 1205 |
   | 303 | 8.0596 | 0.270 | 1.74 | 37.13 | −462.7 | 470.7 |
   | 323 | 8.1040 | 0.270 | 3.70 | 17.66 | −210.9 | 226.9 |

   Checked by hand at 323 K: t_tr = 17.66 ns ✔, τ_G,HF = 437.8 ps, f_ecc = 437.8/226.9 = 1.93 ✔.
   KWW (Tables S2, S3, 323 K): short A_K = 0.159, τ_K = 20.2 ps, β_K = 0.469 gives
   τ_G,KWW = 7.3 ps; long 0.219, 62.0 ps, 0.562 gives 22.4 ps. Fit windows scale with
   temperature (200 to 2000 ps at 323 K, 1600 to 16000 ps at 263 K); the difference is
   integrated up to t* = 5 ps at every temperature.
4. **The test system of the package**, stored tables, 298 to 358 K: `hf_check.json` of the Job
   (τ_G, Δτ_G, f_ecc, J^n at 0.01 to 40 MHz), to 1 % (PLAN WP6). 0.1 with the correction switched
   off is the second comparison (PLAN WP4).

## Out of scope for 1.0

- Extrapolation to infinite system size (P 41; erratum: ΔJ^n scaled by Δτ_G,∞/Δτ_G,N): needs
  several box sizes.
- Random-walker Monte Carlo of P section III A: it derived θ. The exact function replaces it for
  new tables.
- CSA relaxation of ¹⁹F (T: negligible up to 35.7 MHz).
- Cross-relaxation between ¹H and ¹⁹F and between groups (idea R1 in `docs/ideas-rated.md`).

## Open points

1. **t_tr: settled**, L²/(16π D') (erratum, S 27). θ = 2.53 is the value in the FreeDRelax random
   walker (`rwmc`, option `-sfac 2.53`). To read in WP3: `scale_freed_hwang.f` and
   `sdens_freed_hwang.f`, that s(u) is applied up to t_tr as written here.
2. P prints τ_G,HF = 9/4 · d/D' in the text below eq. 32; eq. 23, (4/9) d²/D', is the correct
   one (reproduces Table I: 3.58 ps + 0.73 ps = 4.31 ps at 298 K) ✔.
3. Which D' belongs in the model part (section *Diffusion input*). Default taken, both reported.
4. Unlike-spin inter pairs (H-F): P and T treat like spins only. The HF model is used unchanged with
   D' = D_i + D_j and d from the pair sum. Measured: the difference function of H-F behaves like
   that of the like pairs (A2). Stated as the assumption of the package.
5. The factor 3 in P 25 (section *Finite sampling volume*). Question for the authors.
6. The `followed` estimator has run on synthetic positions only (PLAN WP2, WP8).
