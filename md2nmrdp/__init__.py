"""NMR relaxation dispersion profiles from molecular-dynamics trajectories of liquids.

Entry points: `NMRD` (one analysis, declared by its config file), `Profile` (its result) and `FFC` (measured
profiles). The 2023 code stays importable as ``md2nmrdp.nmrd`` (class ``DDrelax``) in an environment with
SciPy < 1.14. The entry points are imported on first use, so that importing the 2023 code needs none of the 1.0
dependencies.
"""

__version__ = "1.0.0.dev0"
__all__ = ["NMRD", "Profile", "FFC"]


def __getattr__(name):
    if name in __all__:
        from . import experiment, profile
        return getattr(experiment if name == "FFC" else profile, name)
    raise AttributeError(f"module 'md2nmrdp' has no attribute {name!r}")
