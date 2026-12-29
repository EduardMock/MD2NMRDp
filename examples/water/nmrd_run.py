"""Water example, NMRD stage: G(t), G(0) and MSD of the 298 K run, then the 1H profile and its corrections.

Writes run/analysis/298K/nmrd.npz (compute), run/results/profile.npz and run/results/profile.png.
Run through Slurm from examples/water (the job runs in its scratch directory):
    sbatch nmrd.sbatch              compute and profile (about 30 min on platzhirsch)
    sbatch nmrd.sbatch run          profile only, from the existing nmrd.npz
"""
import sys
from pathlib import Path

import numpy as np

from md2nmrdp import NMRD
from md2nmrdp.profile import Table

here = Path(__file__).resolve().parent

if __name__ == "__main__":          # compute starts worker processes that import this file again
    nmrd = NMRD(here / "nmrd.yaml")
    print(nmrd.groups())

    # Trajectory stage
    if "run" not in sys.argv[1:]:
        print("wrote", nmrd.compute(temperature=298), flush=True)
    print(nmrd.plan())

    # Profile
    profile = nmrd.run()
    print(profile.corrections().table())
    H = profile.sel(nucleus="H", temperature=298).table(split="contribution")
    print(Table({k: np.asarray(v)[::20] for k, v in H.items()}))
    print(profile.diffusion())
    print(profile.provenance)
    profile.save(here / "run/results")
    profile.plot().savefig(here / "run/results/profile.png", dpi=150)
