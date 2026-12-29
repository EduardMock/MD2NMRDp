"""Rerunning DDrelax of 0.1 on p222h_ntf2 at 298 K reproduces the numbers frozen by freeze_v01.py.

Runs in the old env md2nmrd only:  ENV_NAME=md2nmrd sbatch scripts/pytest.sbatch tests/test_regression_v01.py
Same code, same input, same env: the numbers agree to rounding (rtol 1e-10, atol 1e-12 of the array maximum).
"""
from pathlib import Path

import numpy as np
import pytest

REFERENCE = Path(__file__).parent / "data" / "v01_p222h_ntf2_298K.npz"


@pytest.fixture(scope="module")
def frozen():
    try:
        import freeze_v01
    except ImportError as err:  # target env: SciPy >= 1.14 has no simps
        pytest.skip(f"md2nmrdp.nmrd (0.1) does not import here: {err}")
    if not REFERENCE.exists():
        pytest.skip(f"no frozen numbers: {REFERENCE} (make them with tests/freeze_v01.sbatch)")
    if not freeze_v01.SYSTEM_PATH.exists():
        pytest.skip(f"no input data: {freeze_v01.SYSTEM_PATH}")
    with np.load(REFERENCE) as ref:
        return {k: ref[k] for k in ref.files}, freeze_v01.compute()


def test_rerun_reproduces_frozen_numbers(frozen):
    ref, new = frozen
    assert set(new) == {k for k in ref if not k.startswith("meta_")}
    for key, value in new.items():
        value = np.asarray(value)
        if value.dtype.kind in "US":
            np.testing.assert_array_equal(value, ref[key], err_msg=key)
        else:
            atol = 1e-12 * np.abs(ref[key]).max()
            np.testing.assert_allclose(value, ref[key], rtol=1e-10, atol=atol, err_msg=key)
