"""Split the profile of every nucleus into the baths that relax it, for any config with computed temperatures.

Run: python examples/spin_baths/split_baths.py examples/water/quickstart.yaml
"""
import sys

from md2nmrdp import NMRD
from md2nmrdp.profile import Table

profile = NMRD(sys.argv[1]).run()
for nucleus in profile.nuclei:
    for T in profile.temperatures_K:
        table = profile.sel(nucleus=nucleus, temperature=T).table(split="pair")
        print(f"\n{nucleus} at {T:g} K, R1 / s^-1 by bath (observed-partner)")
        print(Table({k: v[::40] for k, v in table.items()}))
