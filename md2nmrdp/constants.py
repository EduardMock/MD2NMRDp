"""Physical constants and nuclear properties in SI units.

MU0, HBAR, KB: CODATA 2022 (Mohr et al., Rev. Mod. Phys. 97, 025002 (2025)); HBAR and KB are exact.
GAMMA_RAD_S_T: gyromagnetic ratios in rad s^-1 T^-1, IUPAC 2001 (Harris et al., Pure Appl. Chem. 73,
1795 (2001), Table 1). Keys are element symbols of the nuclei 1H, 19F, 31P.
"""
from math import pi

MU0 = 1.25663706127e-6          # N A^-2
HBAR = 6.62607015e-34 / (2 * pi)  # J s
KB = 1.380649e-23               # J K^-1

GAMMA_RAD_S_T = {"H": 26.7522128e7, "F": 25.18148e7, "P": 10.8394e7}
SPIN = {"H": 0.5, "F": 0.5, "P": 0.5}
