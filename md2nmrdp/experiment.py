"""Measured NMRD profiles (fast field cycling, Stelar SpinMaster) and their comparison with a `Profile`.

``FFC.load(path)`` reads Stelar export files (``.sef``: field BRLX, R1 and its error per zone). Nucleus and
temperature come from the Stelar data file (``.sdf``, header keys ``NUC`` and ``TEMP`` in degrees Celsius) that the
export names in its ``File`` column, when it lies next to the export; else from the file name or its folder
(``<sample>_1H_298.sef``, ``298K/<sample>_19F.sef``). BRLX is the Larmor frequency of the observed nucleus in MHz;
where the ``.sdf`` holds ``B0`` (T) and ``BACQ`` (MHz) this is checked. A ``.sdf`` alone holds the raw magnetisation
decays, not R1, and is refused.
"""
import re
from pathlib import Path

import numpy as np

from .constants import GAMMA_RAD_S_T
from .profile import Table

ISOTOPES = {"1H": "H", "19F": "F", "31P": "P"}
TEMPERATURE_TOLERANCE_K = 0.5   # a measured temperature matches a simulated one inside this distance
UNIT_TOLERANCE = 0.02           # largest relative difference of BACQ from the Larmor frequency at B0


class FFC:
    """Measured R1 of one or several files: one entry per zone.

    Attributes
    ----------
    nucleus, file : ndarray of str
        Observed nucleus ("H", "F", "P") and source file of each zone.
    temperature_K, field_MHz, R1_per_s, R1_err_per_s : ndarray
        Temperature in K, Larmor frequency of the observed nucleus in MHz, R1 and its error in s^-1.
    """

    def __init__(self, columns):
        for key, value in columns.items():
            setattr(self, key, np.asarray(value))

    def __repr__(self):
        sets = sorted(set(zip(self.nucleus.tolist(), self.temperature_K.tolist())))
        return f"FFC: {len(self.R1_per_s)} zones, " + ", ".join(f"{n} {T:g} K" for n, T in sets)

    @classmethod
    def load(cls, path):
        """Read one ``.sef`` file or all ``.sef`` files of a folder.

        Raises
        ------
        ValueError
            No ``.sef`` file, a file that is not a Stelar export, or a nucleus or temperature that neither a
            ``.sdf`` nor the names give (the message says how to name the file).
        """
        path = Path(path)
        files = sorted(path.glob("*.sef")) if path.is_dir() else [path]
        if not files or files[0].suffix != ".sef":
            raw = " (a .sdf holds the raw decays, not R1: export the profile as .sef in the Stelar software)"
            raise ValueError(f"{path}: no .sef file{raw if path.suffix == '.sdf' or any(path.glob('*.sdf')) else ''}")
        parts = [_read(f) for f in files]
        return cls({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})

    def _mask(self, nucleus, temperature_K):
        """Zones of *nucleus* measured within TEMPERATURE_TOLERANCE_K of *temperature_K*."""
        return (self.nucleus == nucleus) & (np.abs(self.temperature_K - temperature_K) <= TEMPERATURE_TOLERANCE_K)


class Comparison:
    """Measured against simulated R1 per nucleus and temperature: `scaling` (one factor each, with the rms
    deviation before and after scaling) and `residuals` (every measured field); `fit` states the fit."""

    fit = ("R1_exp = scaling * R1_MD per nucleus and temperature; least squares of (R1_exp - scaling R1_MD) / R1_exp "
           "over the measured fields inside the simulated range; R1_MD interpolated linearly in log field, log R1")

    def __init__(self, scaling, residuals):
        self.scaling, self.residuals = scaling, residuals

    def __repr__(self):
        return f"{self.fit}\n{self.scaling}"


def compare(profile, ffc):
    """Return the `Comparison` of *profile* with the measured *ffc* at the nuclei and temperatures of both."""
    res = {k: [] for k in ("nucleus", "T/K", "field/MHz", "R1_exp/s^-1", "R1_MD/s^-1", "deviation/%")}
    sc = {k: [] for k in ("nucleus", "T/K", "scaling", "rms/%", "rms scaled/%", "points", "from/MHz", "to/MHz")}
    for nucleus in profile.nuclei:
        for T in sorted(set(profile.terms["temperature_K"][profile.terms["nucleus"] == nucleus].tolist())):
            p = profile.sel(nucleus=nucleus, temperature=T)
            m = ffc._mask(nucleus, T)
            f, e = ffc.field_MHz[m], ffc.R1_per_s[m]
            inside = (f >= p.field_MHz[0]) & (f <= p.field_MHz[-1])
            if not inside.any():
                continue
            f, e = f[inside], e[inside]
            md = np.exp(np.interp(np.log(f), np.log(p.field_MHz), np.log(p.R1_per_s)))
            q = md / e
            c = q.sum() / (q**2).sum()
            for key, v in zip(res, (nucleus, T, f, e, md, 100 * (e / md - 1))):
                res[key] += list(np.broadcast_to(v, f.shape))
            for key, v in zip(sc, (nucleus, T, c, 100 * np.sqrt(np.mean((e / md - 1) ** 2)),
                                   100 * np.sqrt(np.mean((e / (c * md) - 1) ** 2)), len(f), f.min(), f.max())):
                sc[key].append(v)
    if not sc["nucleus"]:
        raise ValueError(f"no measured field inside the simulated range at a simulated nucleus and temperature: "
                         f"measured {ffc!r}; simulated nuclei {', '.join(profile.nuclei)} at "
                         f"{', '.join(f'{T:g}' for T in profile.temperatures_K)} K, "
                         f"{profile.field_MHz[0]:g} to {profile.field_MHz[-1]:g} MHz")
    return Comparison(Table({k: np.array(v) for k, v in sc.items()}), Table({k: np.array(v) for k, v in res.items()}))


def _read(path):
    """Columns of one ``.sef`` file, with nucleus and temperature from its ``.sdf`` or its names."""
    lines = path.read_text(errors="replace").splitlines()
    names = [c.strip("_") for c in lines[2].split()] if len(lines) > 2 else []
    if not {"BRLX", "R1", "+-err(R1)"} <= set(names):
        raise ValueError(f"{path}: not a Stelar export (.sef): no columns BRLX, R1, +-err(R1) in line 3")
    rows = [line.split() for line in lines[3:] if line.strip()]
    col = {k: np.array([float(r[names.index(k)]) for r in rows]) for k in ("BRLX", "R1", "+-err(R1)")}
    sdf = path.parent / rows[0][names.index("File")] if "File" in names and len(rows[0]) > names.index("File") else None
    head = _header(sdf) if sdf and sdf.exists() else {}
    nucleus = ISOTOPES.get(head.get("NUC")) or _from_names(path, "|".join(ISOTOPES), "nucleus")
    nucleus = ISOTOPES.get(nucleus, nucleus)
    T = float(head["TEMP"]) + 273.15 if "TEMP" in head else float(_from_names(path, r"\d{3}(?:\.\d+)?", "temperature"))
    if "B0" in head and "BACQ" in head:
        ratio = 2 * np.pi * float(head["BACQ"]) * 1e6 / (GAMMA_RAD_S_T[nucleus] * float(head["B0"]))
        if abs(ratio - 1) > UNIT_TOLERANCE:
            raise ValueError(f"{sdf}: BACQ {head['BACQ']} MHz at B0 {head['B0']} T is not the Larmor frequency of "
                             f"{nucleus} (ratio {ratio:.4f}); the fields of {path.name} are not in MHz of {nucleus}")
    n = len(rows)
    return dict(nucleus=np.full(n, nucleus), temperature_K=np.full(n, T), field_MHz=col["BRLX"], R1_per_s=col["R1"],
                R1_err_per_s=col["+-err(R1)"], file=np.full(n, path.name))


def _header(sdf):
    """Keys of the first zone of a Stelar data file (up to ``DATA``)."""
    head = {}
    with open(sdf, errors="replace") as f:
        for line in f:
            key, _, value = line.partition("=")
            if key.strip() == "DATA":
                break
            head.setdefault(key.strip(), value.split("[")[0].strip())
    return head


def _from_names(path, pattern, what):
    """The one token of *pattern* between separators in the file name, else in the folder name."""
    for name in (path.stem, path.parent.name):
        found = set(re.findall(rf"(?:^|[_\-\s])({pattern})K?(?=$|[_\-\s.])", name))
        if len(found) == 1:
            return found.pop()
        if found:
            raise ValueError(f"{path}: several values for the {what} in '{name}': {', '.join(sorted(found))}")
    hint = f"nuclei: {', '.join(ISOTOPES)}" if what == "nucleus" else "temperature in K, three digits"
    raise ValueError(f"{path}: no {what} in a .sdf next to it, the file name or the folder name. Name the file like "
                     f"<sample>_1H_298.sef ({hint}) or keep its .sdf next to it.")
