<p align="center">
  <img src="docs/assets/banner.svg" alt="md2nmrdp: from molecular dynamics to NMR relaxation dispersion" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-0C5DA5" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/version-1.0.0.dev0-FF9500" alt="Version 1.0.0.dev0">
  <img src="https://img.shields.io/badge/nuclei-%C2%B9H%20%C2%B7%20%C2%B9%E2%81%B9F%20%C2%B7%20%C2%B3%C2%B9P-008080" alt="Nuclei 1H, 19F, 31P">
</p>

<p align="center">
  <a href="#try-it-water-in-ten-seconds">Try it</a> ·
  <a href="#spin-baths">Spin baths</a> ·
  <a href="#your-own-liquid">Your own liquid</a> ·
  <a href="#install">Install</a> ·
  <a href="docs/manual.md">Manual</a> ·
  <a href="#papers">Papers</a>
</p>

md2nmrdp reads the trajectory of a liquid and gives the longitudinal relaxation rate R₁ of ¹H, ¹⁹F and ³¹P
as a function of the Larmor frequency: the NMR relaxation dispersion (NMRD) profile. It splits R₁ into its
intra- and intermolecular dipolar parts, into pairs of nuclei and into groups such as CH₃ or CF₃.
Every rate carries a standard error and a record of how it was made.

## A spin relaxes because its neighbours move

<table>
  <tr>
    <td width="50%"><img src="docs/assets/phosphonium_intra.gif" alt="A triethylphosphonium cation moves, glowing lines join its PH proton to its other protons"></td>
    <td width="50%"><img src="docs/assets/phosphonium_anion.gif" alt="A phosphonium cation and a bistriflimide anion move, glowing lines show the H-F couplings"></td>
  </tr>
  <tr>
    <td><b>Inside one ion.</b> The PH proton of [HP₂₂₂]⁺ and its couplings to the other protons of the cation.
    Rotation changes their direction.</td>
    <td><b>Between two ions.</b> The ¹H-¹⁹F couplings of the cation to an [NTf₂]⁻ anion. Diffusion changes
    their direction and length.</td>
  </tr>
</table>

The brighter the line, the stronger the coupling. The simulation gives this noise directly. md2nmrdp turns it into R₁:

```mermaid
flowchart LR
  A[MD trajectory] --> B["G(t)<br>intra and inter"]
  B --> C["long-time part<br>KWW, Hwang-Freed"]
  C --> D["J(ω)"] --> E["R₁(ν)<br>with errors"] --> F[FFC experiment]
```

## Try it: water in ten seconds

The repository holds the correlation functions of the 8192 TIP4P/2005 water molecules of
[Paschek et al., J. Chem. Phys. 160, 074102 (2024)](https://doi.org/10.1063/5.0191052), at 273 and 298 K. So this runs without a trajectory:

```python
from md2nmrdp import NMRD

profile = NMRD("examples/water/quickstart.yaml").run()
water = profile.sel(nucleus="H", temperature=298)
print(water.table(split="contribution"))            # field/MHz, intra, inter, total, error
water.plot().savefig("water.png")
```

<img src="docs/assets/water_profile.png" alt="Proton relaxation rate of water at 273 and 298 K against frequency: total, intra and inter, with the experimental values" width="100%">

The grey band is the range of field cycling.

| R₁(¹H) | md2nmrdp / s⁻¹ | experiment / s⁻¹ |
| --- | --- | --- |
| 273 K, total, 28 MHz | 0.661 | 0.578, measured |
| 298 K, total, 28 MHz | 0.312 | 0.280 ± 0.003, measured |
| 298 K, intra, 20 MHz | 0.176 | 0.170, derived from mixtures |
| 298 K, inter, 20 MHz | 0.136 | 0.110, derived from mixtures |

md2nmrdp gives the numbers of the paper within 1 %. The total is still 11 to 14 % above experiment, because of the water model:
TIP4P/2005 is rigid and classical. Its H-H distance is too short (0.1514 instead of 0.1541 nm) and it turns too slowly, so the
intramolecular part is too large. With both corrected, theory gives 0.140 + 0.138 = 0.278 s⁻¹ at 298 K
([Paschek et al., arXiv:2411.12545](https://arxiv.org/abs/2411.12545)). This also puts the older experimental split in doubt.

What the 298 K profile is made of: the correlation functions with their long-time models, and the diffusion of the molecules.
[`examples/water/quickstart.py`](examples/water/quickstart.py) draws these figures.

<img src="docs/assets/water_dynamics.png" alt="Three panels: intramolecular correlation function with KWW fit, intermolecular correlation function with Hwang-Freed model, mean square displacement" width="100%">

## Spin baths

A bath is the set of spins that relaxes the observed nucleus. You choose the baths with `pairs`
(*observed-partner*) and look at them one by one with `sel` and `table`:

| You want | `pairs` in the config | Call |
| --- | --- | --- |
| ¹H relaxed by ¹H (water) | `["H-H"]` | `profile.sel(nucleus="H", temperature=298)` |
| ¹H relaxed by ¹H and ¹⁹F | `["H-H", "H-F"]` | `...table(split="pair")` |
| ¹⁹F relaxed by ¹⁹F and ¹H | `["F-F", "F-H"]` | `profile.sel(nucleus="F", pair="F-H", temperature=298)` |
| ³¹P relaxed by the protons around it | `["P-H"]` | `profile.sel(nucleus="P", temperature=298)` |
| CH₃ protons relaxed by the CF₃ of the anion | `["H-H", "H-F"]` | `profile.sel(group="CH3", partner="CF3", temperature=298)` |

<img src="docs/assets/spin_baths.png" alt="Model rates of 1H, 19F and 31P, each relaxed by a bath of 1H, 19F or 31P" width="100%">

A model liquid with equal baths: only the nuclei differ. At low field a ¹H bath relaxes ¹H most strongly, and like spins count 3/2 times
more than unlike spins.

More in [`examples/spin_baths`](examples/spin_baths/README.md).

## What the profile tells you

<p align="center"><img src="docs/assets/dispersion.gif" alt="The relaxation dispersion of a model liquid shifts to lower frequency as diffusion slows down" width="80%"></p>

A model liquid (Hwang-Freed) whose diffusion slows down from D' = 4 × 10⁻⁹ to 4 × 10⁻¹² m² s⁻¹. Slower diffusion raises R₁ and moves the
dispersion into the range of field-cycling (FFC) instruments (blue band). md2nmrdp reads the
diffusion coefficient back from the profile (`profile.diffusion()`), compares with measured profiles
(`profile.compare(ffc)`), fits BPP, Cole-Davidson and VFT models (`fit`) and builds master curves over temperature
(`superpose`).

## Your own liquid

A config file says what was simulated (`nmrd.yaml`, see the [manual](docs/manual.md#3-the-config-file)):

```yaml
root:         data
system:       my_liquid
residues:     {cation: TEP, anion: NTF2}
pairs:        ["H-H", "H-F", "F-F", "F-H"]
temperatures: [298, 318, 338, 358]
runs:         [nvt]
correction:   {kww_fit_ps: {H-H: [200, 2000], F-F: [200, 2000]}}
```

```python
from md2nmrdp import NMRD

if __name__ == "__main__":                 # compute starts worker processes that import this file
    nmrd = NMRD("nmrd.yaml")
    nmrd.compute(temperature=298)          # trajectory stage: minutes to hours, one Slurm job per temperature
    # after all temperatures:
    profile = nmrd.run()                   # profiles of all temperatures, pairs and fields: seconds
    profile.plot().savefig("profile.png")
```

`compute` finds the groups and calculates G(t), G(0) and the mean square displacement. `run` adds the long-time part that a finite run in a
finite box cannot sample (Hwang-Freed between molecules, KWW inside them). It refuses results that are not
converged, and says why and what to do.

## Install

Python 3.11 or newer with numpy, scipy, matplotlib, MDAnalysis, RDKit and PyYAML.

With micromamba (or conda), from a clone of this repository:

```bash
micromamba create -p /path/to/envs/md2nmrdp -c conda-forge python=3.14 numpy scipy matplotlib mdanalysis rdkit pyyaml pytest
micromamba activate /path/to/envs/md2nmrdp
pip install -e . --no-deps          # or: a .pth file with the path of the clone, see the manual
python -c "import md2nmrdp; print(md2nmrdp.__version__)"
```

`pyproject.toml` declares the package and its dependencies (setuptools build), so `pip install -e .`
can also take the dependencies from PyPI (not tested). At the PCI group in Rostock the environment exists:
`micromamba activate md2nmrdp`.

## Documents

- [docs/manual.md](docs/manual.md): the user manual (config, planning, cluster, profiles, checks,
  experiment, method, old data, all calls).
- [examples/water/](examples/water/README.md): the profile of water from the stored correlation functions of Paschek et al. 2024 (8192
  molecules), and the full way from an MD run of 2048 molecules to the profile.
- [examples/spin_baths/](examples/spin_baths/README.md): one nucleus and its baths, with a config for three nuclei.
- [docs/assets/](docs/assets/README.md): logo, figures and movies, and how to make them again.
- [specs/](specs/): the physics in detail (Hwang-Freed correction, trajectory stage, equivalent groups).

## Status

Version 1.0.0.dev0. The licence is not decided yet; there is no `LICENSE` file.
The 2023 code (class `DDrelax`) is still importable as `md2nmrdp.nmrd` in an environment with SciPy < 1.14.

## Papers

**The method**

- D. Paschek, J. Busch, E. Mock, R. Ludwig, A. Strate, *Computing the frequency-dependent NMR relaxation of ¹H nuclei in liquid water*,
  J. Chem. Phys. 160, 074102 (2024). [Paper](https://doi.org/10.1063/5.0191052) · [arXiv](https://arxiv.org/abs/2312.02712) ·
  [Erratum](https://doi.org/10.1063/5.0238357)
- D. Paschek, J. Busch, A. M. Chiramel Tony, R. Ludwig, A. Strate, N. Stolte, H. Forbert, D. Marx, *When theory meets experiment: What does it
  take to accurately predict ¹H NMR dipolar relaxation rates in neat liquid water from theory?*, J. Chem. Phys. 162, 054501 (2025).
  [Paper](https://doi.org/10.1063/5.0249826) · [arXiv](https://arxiv.org/abs/2411.12545)
- A. M. Chiramel Tony, L. Kruse, J. Busch, A. Strate, R. Ludwig, D. Paschek, *Deciphering the anion dynamics in the fully deuterated
  pyridinium-based ionic liquid [C₅Py][NTf₂] via ¹⁹F fast field cycling NMR relaxometry and MD simulation*,
  Phys. Chem. Chem. Phys. 28, 22710 (2026). [Paper](https://doi.org/10.1039/d6cp02652d)

**The models behind it**

- L.-P. Hwang, J. H. Freed, *Dynamic effects of pair correlation functions on spin relaxation by translational diffusion in liquids*,
  J. Chem. Phys. 63, 4017 (1975). [Paper](https://doi.org/10.1063/1.431841)
- Y. Ayant, E. Belorizky, J. Aluzon, J. Gallice, *Calcul des densités spectrales résultant d'un mouvement aléatoire de translation en
  relaxation par interaction dipolaire magnétique dans les liquides*, J. Phys. (Paris) 36, 991 (1975).
  [Paper](https://doi.org/10.1051/jphys:019750036010099100)
- I.-C. Yeh, G. Hummer, *System-size dependence of diffusion coefficients and viscosities from molecular dynamics simulations with periodic
  boundary conditions*, J. Phys. Chem. B 108, 15873 (2004). [Paper](https://doi.org/10.1021/jp0477147)
