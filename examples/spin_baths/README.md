# Spin baths

The nucleus you observe relaxes because of the spins around it, its bath. In md2nmrdp a bath is the second name of
a pair: `"H-F"` is ¹H relaxed by ¹⁹F. Every bath is a part of R₁, and the parts add up to the total.

| File | Content |
| --- | --- |
| `model_baths.py` | a model liquid, no data needed: the same bath made of ¹H, ¹⁹F or ³¹P |
| `split_baths.py` | prints R₁ of every nucleus split by bath, for any config |
| `ionic_liquid.yaml` | a config with all pairs of ¹H, ¹⁹F and ³¹P, to adapt to your runs |

## Without data

```bash
python examples/spin_baths/model_baths.py
python examples/spin_baths/split_baths.py examples/water/quickstart.yaml      # one bath: H-H
```

![Model rates of three nuclei in three baths](../../docs/assets/spin_baths.png)

The distance (0.3 nm), the diffusion (2 × 10⁻¹¹ m² s⁻¹) and the spin density (40 nm⁻³) are the same for every bath.
What remains is the nucleus:

- R₁ scales with γ² of both nuclei, so ³¹P is a weak bath and relaxes slowly itself.
- Like spins count 3/2 times more than unlike spins at low field.
- ¹H and ¹⁹F have almost the same γ. Their rate contains J(ω_H − ω_F), which disperses only at high field. Above about
  100 MHz an ¹⁹F bath therefore relaxes ¹H more than a ¹H bath does.

## With your own data

Adapt `ionic_liquid.yaml`, run `compute` once per temperature
([manual, chapter 5](../../docs/manual.md#5-the-trajectory-stage-on-a-cluster)), then:

```python
from md2nmrdp import NMRD

profile = NMRD("ionic_liquid.yaml").run()

# ¹H and all its baths
H = profile.sel(nucleus="H", temperature=298)
print(H.table(split="pair"))                       # H-H, H-F, H-P, total

# ¹⁹F relaxed by the protons of the cation only
FH = profile.sel(pair="F-H", temperature=298)
FH.R1_per_s

# One group and one bath: methyl protons next to the CF3 of the anion
profile.sel(group="CH3", partner="CF3", temperature=298).R1_per_s
```

- A pair that is not in `pairs` is missing from R₁. For the full ¹H profile give every pair that starts with `H`.
- Each nucleus has its own frequency axis: 10 MHz for ¹⁹F is another field than 10 MHz for ¹H.
- The rates are those of independent baths at equilibrium. Cross-relaxation between baths is not included.
- Nuclei: ¹H, ¹⁹F and ³¹P.
