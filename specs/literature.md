# Literature the package implements

Three sources define the physics. PDFs are in `docs/refs/` (not in git). Equation numbers in
docstrings refer to these documents; the working equations are collected in
[hwang-freed-correction.md](hwang-freed-correction.md).

| Key | Source | PDF | Status in the code |
| --- | --- | --- | --- |
| `Mock_thesis` | E. Mock, *Predicting NMR Relaxation Properties of Phosphonium Ionic Liquids: A "First Principles" based Approach*, master thesis, University of Rostock (title page: submitted 22.02.2022; archive and defence dated February 2023) | `docs/refs/Mock_master_thesis.pdf` (original: `~/Masterarbeit_archiv_Eduard_Mock.zip`) | implemented in 0.1 (`DDrelax`) |
| `Paschek_2024` | D. Paschek, J. Busch, E. Mock, R. Ludwig, A. Strate, *Computing the frequency-dependent NMR relaxation of ¹H nuclei in liquid water*, J. Chem. Phys. 160, 074102 (2024); arXiv:2312.02712v2. Erratum: J. Chem. Phys. 161, 139902 (2024) | `docs/refs/Paschek_2024_arXiv2312.02712v2.pdf` (arXiv version; Zotero item 228), `docs/refs/Paschek_2024_erratum.pdf` | **not implemented**; 0.1 has only a draft of the t^(-3/2) tail |
| `Tony_2026` | A. M. Chiramel Tony, L. Kruse, J. Busch, A. Strate, R. Ludwig, D. Paschek, *Deciphering the anion dynamics in the fully deuterated pyridinium-based ionic liquid [C5Py][NTf2] via ¹⁹F fast field cycling NMR relaxometry and MD simulation*, Phys. Chem. Chem. Phys. 28, 22710 (2026), DOI 10.1039/d6cp02652d | `docs/refs/Tony_2026.pdf`, `docs/refs/Tony_2026_SI.pdf` | **not implemented** |

Equation numbers: the erratum cites the journal numbering of `Paschek_2024`, which runs two
ahead of the arXiv numbering in the last part (journal 42, 43, 45 = arXiv 40, 41, 43). The
specs use the arXiv numbers, and the SI numbers (S..) of `Tony_2026` where they are clearer.

Not on disk: the follow-up D. Paschek et al., *When theory meets experiment: what does it take
to accurately predict ¹H NMR dipolar relaxation rates in neat liquid water from theory?*,
J. Chem. Phys. 162, 054501 (2025). The SI of `Tony_2026` cites it for t_tr.

**Reference implementation: FreeDRelax** (`github.com/Paschek-Lab/FreeDRelax`, formerly
DrelaxD; Fortran, GPL-3, last change 2024-09). The group's code for the box correction, the
spectral densities and R₁. Its `R1_R2_comb/example/` holds the water case of `Paschek_2024`
with inputs (difference functions, frequencies) and outputs (J(ω), R₁ inter, intra, total at
273 K and 298 K). md2nmrdp does not call it; it is the validation target, and its source
settles any detail the papers leave open. Layout read on 2026-12-21: `R1_R2_comb/example/`
(`r1_inter`, `r1_intra`, `r1_total` with `diff_*.dat`, `Jomega_*`, `R1_*`, `frequency_MHz.inp`),
`R1_R2_comb/src/` (`sdens_freed_hwang.f`, `sdens_kohlrausch.f`), `rwmc/src/` (random walker with a
reflecting wall, `scale_freed_hwang.f`, option `-sfac 2.53` = θ), `MD/<N>/<T>K` (GROMACS inputs).
Its files are GPL-3 and are fetched for the tests, not stored in this repository.
Upstream MDorado (`Paschek-Lab/MDorado`) has no dipolar module; `dipol_relax.py` exists only in the
fork that wrote the 2023 tables. 1.0 does not copy it (PLAN.md, WP2).

Note on `Paschek_2024` eq. 25: the long-time limit of a cut-off Hwang-Freed function derived here is
(λ²/(40√π)) u^(−5/2); the paper prints a ≈ 23.6 = 40√π/3. The factor 3 is open. The method does not
use this equation ([hwang-freed-correction.md](hwang-freed-correction.md)).

## What each source gives the package

**`Mock_thesis`: the 0.1 workflow (sections 3.2, 4.2).**

- R₁ of each nucleus as a sum of intra and inter contributions of like and unlike pairs
  (eqs. 3.7 to 3.10) with the prefactor of eq. 3.11.
- Intra distance factor from the r⁻⁶-weighted distance histogram (eqs. 3.12 to 3.14); inter
  factor from the distance of closest approach d of g(r) (eqs. 3.16 to 3.19).
- G₂(t) averaged over equivalent atom groups with their multiplicities (eq. 3.20), inter over a
  sample of reference residues without distance cut-off.
- Spectral density by Fourier transform of the normalised G₂(t) (section 4.2.3).
- Temperature superposition: time axis scaled with the viscosity ratio from VFT parameters,
  master curve from the three highest temperatures (eqs. 4.1, 4.2, section 4.2.4).
- Known limits stated in the thesis: 50 ns runs do not reach the diffusive decay at low
  temperature; a 0.2 ps time step misses the fast intramolecular decay.

**`Paschek_2024`: the correction to implement.**

- Inter: G = Hwang-Freed model + short-lived difference from MD (eqs. 15, 21, 32, 39, 40);
  exact √ω low-frequency limit (eq. 24).
- Correction of G from MD for the limited sampling volume and periodic boundaries (eqs. 26, 27)
  and the time up to which the corrected G is trusted (eqs. 28, 29).
- Finite-size correction of the diffusion coefficient (Yeh-Hummer, eq. 31).
- Intra: KWW function + short-lived difference from MD (eqs. 35 to 38, 42, 43).

**`Tony_2026`: the same method on an ionic liquid.**

- Proof that it works for ions with spins off-centre: the difference function is negative
  ("eccentricity"), lasts nanoseconds and removes almost half of the Hwang-Freed rate.
- Eccentricity factor and effective distance of closest approach (eqs. 10, 11), to compare
  with d from fitting FFC data.
- Several intra contributions with their own distance and KWW fit ("short" and "long" F-F).
- Experiment compared after one scaling factor for all temperatures.
