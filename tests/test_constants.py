"""Constants against exact SI values and the gyromagnetic ratios of 0.1 (nmrd.py, DDrelax.calc_R1)."""
import numpy as np

from md2nmrdp.constants import GAMMA_RAD_S_T, HBAR, KB, MU0, SPIN


def test_si_constants():
    assert np.isclose(HBAR * 2 * np.pi, 6.62607015e-34, rtol=1e-15)
    assert KB == 1.380649e-23
    assert np.isclose(MU0, 4e-7 * np.pi, rtol=1e-9)


def test_gamma_close_to_0p1_values():
    gamma_hz_t_v01 = {"H": 42.577e6, "F": 40.053e6, "P": 17.253e6}   # nmrd.py, calc_R1
    for nucleus, value in gamma_hz_t_v01.items():
        assert np.isclose(GAMMA_RAD_S_T[nucleus], 2 * np.pi * value, rtol=1e-3)
    assert set(SPIN) == set(GAMMA_RAD_S_T)
