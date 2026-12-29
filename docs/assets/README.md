# Logo, figures and movies

Charts use the style of the PCCP papers, [`md2nmrdp/pccp.mplstyle`](../../md2nmrdp/pccp.mplstyle).
Run from the repository root:

| File | Made by |
| --- | --- |
| `logo.svg`, `banner.svg` | `python docs/assets/src/make_logo.py`: field lines of two coupled dipoles |
| `water_profile.png`, `water_dynamics.png` | `python examples/water/quickstart.py` |
| `spin_baths.png` | `python examples/spin_baths/model_baths.py` |
| `phosphonium_intra.gif`, `phosphonium_anion.gif`, `dispersion.gif` | `python docs/assets/src/make_movies.py` (needs ffmpeg) |

`src/ions.npz` is the short trajectory piece of the movies.
The molecule movies run forth and back while the view swings slowly; the brightness of a line follows r⁻³.
