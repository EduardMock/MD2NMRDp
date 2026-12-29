"""Config file and file discovery.

The config (``nmrd.yaml``, PLAN.md section 2) says what was simulated; `load_config` checks every key and
string and refuses with the list of valid values. Runs are found as ``<root>/<T>K/<run>/``.
"""
from pathlib import Path

import yaml

from .constants import GAMMA_RAD_S_T

REQUIRED = ("root", "system", "residues", "pairs", "temperatures", "runs")
OPTIONAL = ("fields_MHz", "correction", "groups", "estimates")
ESTIMATES = ("d_nm", "D_inter_m2_s")   # for plan() before the simulation: d in nm, D' = D_i + D_j {T: m^2/s}
FIELDS_MHZ = {"min": 0.01, "max": 400.0, "n": 200}
CHOICES = {"inter": ("hwang-freed", "none"), "intra": ("kww", "none"), "diffusion": ("msd", "yeh-hummer")}
CORRECTION = {"inter": "hwang-freed", "intra": "kww", "diffusion": "msd", "msd_fit_ns": [1, 10],
              "kww_fit_ps": None, "master_curve": None, "accept_unconverged": None, "viscosity_mPas": None}


def load_config(path):
    """Read and check the config file *path*; return it as a dict with the defaults filled in.

    ``root`` becomes an absolute Path (relative to the folder of the config file). ``fields_MHz`` and
    ``correction`` get their defaults for missing keys. ``estimates`` (used by ``NMRD.plan`` only) becomes a
    dict; its ``D_inter_m2_s`` is keyed by float temperatures.

    Raises
    ------
    ValueError
        A missing or unknown key, an unknown nucleus in ``pairs``, an unknown correction, temperatures in
        ``correction`` that are not simulated, fewer than two ``master_curve`` temperatures, ``yeh-hummer``
        without ``viscosity_mPas``; the message lists the valid values.
    """
    path = Path(path)
    c = yaml.safe_load(path.read_text()) or {}
    _keys(c, REQUIRED, OPTIONAL, "config")
    c["root"] = (path.parent / c["root"]).resolve()
    if not isinstance(c["residues"], dict) or not c["residues"]:
        raise ValueError("residues: give a mapping of name to residue name, e.g. {cation: TEP, anion: NTF2}")
    for key in ("temperatures", "runs", "pairs"):
        if isinstance(c[key], (str, int, float)):
            c[key] = [c[key]]
    for p in c["pairs"]:
        if not isinstance(p, str) or len(p.split("-")) != 2 or not set(p.split("-")) <= set(GAMMA_RAD_S_T):
            raise ValueError(f"pairs: {p!r} is not a pair of nuclei. Write 'H-F'; nuclei: {', '.join(GAMMA_RAD_S_T)}")

    f = c["fields_MHz"] = FIELDS_MHZ | (c.get("fields_MHz") or {})
    _keys(f, (), FIELDS_MHZ, "fields_MHz")
    if not 0 < f["min"] < f["max"] or int(f["n"]) < 2:
        raise ValueError(f"fields_MHz: needs 0 < min < max and n >= 2, got {f}")

    k = c["correction"] = CORRECTION | (c.get("correction") or {})
    _keys(k, (), CORRECTION, "correction")
    for key, valid in CHOICES.items():
        if k[key] not in valid:
            raise ValueError(f"correction.{key}: {k[key]!r} is not one of {', '.join(valid)}")
    for key in ("master_curve", "accept_unconverged"):
        if extra := set(k[key] or ()) - set(c["temperatures"]):
            raise ValueError(f"correction.{key}: {sorted(extra)} not in temperatures {c['temperatures']}")
    if k["master_curve"] is not None and len(k["master_curve"]) < 2:
        raise ValueError(f"correction.master_curve: give two or more converged temperatures (the error of a transferred "
                         f"result is their spread), got {k['master_curve']}")
    if k["diffusion"] == "yeh-hummer" and not k["viscosity_mPas"]:
        raise ValueError("correction.diffusion: yeh-hummer needs correction.viscosity_mPas {T: value}")
    c.setdefault("groups", None)

    e = c["estimates"] = c.get("estimates") or {}
    _keys(e, (), ESTIMATES, "estimates")
    try:                                                   # YAML reads 2e-11 (no dot) as a string
        if "d_nm" in e:
            e["d_nm"] = float(e["d_nm"])
        D = {float(T): float(v) for T, v in (e.get("D_inter_m2_s") or {}).items()}
    except (AttributeError, TypeError, ValueError):
        raise ValueError(f"estimates: give d_nm: <nm> and D_inter_m2_s: {{T: D' in m^2/s}} (D' = D_i + D_j), got {e}")
    if e.get("d_nm", 1) <= 0 or any(v <= 0 for v in D.values()):
        raise ValueError(f"estimates: d_nm and D_inter_m2_s must be positive, got {e}")
    if extra := set(D) - {float(T) for T in c["temperatures"]}:
        raise ValueError(f"estimates.D_inter_m2_s: {sorted(extra)} not in temperatures {c['temperatures']}")
    e["D_inter_m2_s"] = D
    return c


def run_directories(config, temperature_K):
    """Return run name -> folder ``<root>/<T>K/<run>`` of one temperature; refuse a missing folder."""
    dirs = {run: config["root"] / f"{temperature_K:g}K" / run for run in config["runs"]}
    if missing := [str(d) for d in dirs.values() if not d.is_dir()]:
        raise FileNotFoundError(f"{temperature_K:g} K: no run folder {', '.join(missing)}")
    return dirs


def _keys(d, required, optional, where):
    """Refuse missing and unknown keys of *d*, listing the valid ones."""
    if not isinstance(d, dict):
        raise ValueError(f"{where}: expected a mapping, got {d!r}")
    if missing := [k for k in required if k not in d]:
        raise ValueError(f"{where}: missing {', '.join(missing)}")
    if unknown := [k for k in d if k not in (*required, *optional)]:
        raise ValueError(f"{where}: unknown key {', '.join(map(str, unknown))}; valid: {', '.join((*required, *optional))}")
