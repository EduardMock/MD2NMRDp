"""Dipolar correlation functions G(t) of one temperature: the file format, its writers and its loader.

One ``.npz`` file per temperature holds one or more runs (the time regimes of old data are kept apart, one
run each; the choice and stitching of runs is the job of the profile stage). Every array is in SI units and
carries its unit in its name. A row of ``g_m6[row, block, time]`` is one (observed group, partner group,
contribution); the name ``"all"`` for the observed or the partner group means that the row is not resolved
by group: it holds every spin of that nucleus in that residue (observed: the population-weighted mean,
partner: the sum). The 2023 tables give ``"all"`` for both sides of every intermolecular row, so a split of
the inter part by group must be refused for them.

Writers: `from_trajectory` (results of ``md2nmrdp.trajectory``, Å and frames converted here) and
`read_tables` (2023 MDorado text tables, ps and Å^-6). `save` writes runs to one file, `load` reads them.
"""
import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__

ESTIMATORS = ("minimum-image", "followed")
PER_DECADE = 500   # points per decade of the log-time grid onto which `read_tables` averages a table


@dataclass(frozen=True, eq=False)
class Correlations:
    """G(t) of one run at one temperature, SI units.

    Rows: ``observed``, ``partner`` (group name or ``"all"``), ``observed_residue``, ``partner_residue``,
    ``contribution`` (``"intra"`` or ``"inter"``) and ``nuclei`` (``"H-F"``: observed-partner) describe each
    row. Blocks are independent estimates (blocks of time origins, or reference residues of the 2023 tables);
    a block that does not exist for a row is nan. ``partner_density_m3`` is the number density of the
    partner spins in other molecules (nan for intra). ``r_max_m`` is the cut-off of the followed pairs: inf
    for intra, nan for minimum-image tables (all pairs of the box). ``group_spins`` counts the spins of each
    group in the box.
    """
    run: str
    temperature_K: float
    estimator: str
    box_m: np.ndarray                 # (3,)
    run_s: float
    t_s: np.ndarray                   # (time,)
    g_m6: np.ndarray                  # (row, block, time)
    g0_m6: np.ndarray                 # (row, block) structural G(0)
    observed: np.ndarray              # (row,)
    partner: np.ndarray
    observed_residue: np.ndarray
    partner_residue: np.ndarray
    contribution: np.ndarray
    nuclei: np.ndarray
    partner_density_m3: np.ndarray
    r_max_m: np.ndarray
    groups: np.ndarray                # (group,)
    group_residue: np.ndarray
    group_nucleus: np.ndarray
    group_spins: np.ndarray
    residues: np.ndarray              # (residue,)
    diffusion_m2_s: np.ndarray        # (residue, block), nan if not known
    msd_t_s: np.ndarray               # (lag,), empty if no MSD
    msd_m2: np.ndarray                # (residue, block, lag)
    provenance: str

    def __post_init__(self):
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"estimator {self.estimator!r}: valid are {', '.join(ESTIMATORS)}")
        n = len(self.observed)
        if self.g_m6.shape != (n, self.g_m6.shape[1], len(self.t_s)) or self.g0_m6.shape != self.g_m6.shape[:2]:
            raise ValueError(f"run {self.run}: g_m6 {self.g_m6.shape}, g0_m6 {self.g0_m6.shape} do not fit "
                             f"{n} rows and {len(self.t_s)} times")


def save(path, runs):
    """Write the runs of one temperature (a list of `Correlations`) to one ``.npz`` file."""
    out = {"runs": np.array([c.run for c in runs])}
    for c in runs:
        out.update({f"{c.run}/{k}": np.asarray(v) for k, v in dataclasses.asdict(c).items()})
    np.savez(path, **out)


def load(path):
    """Read a file written by `save`.

    Returns
    -------
    dict of str to Correlations
        Run name -> its correlation functions, in the order they were written.
    """
    with np.load(path) as f:
        fields = [x.name for x in dataclasses.fields(Correlations)]
        return {run: Correlations(**{k: _value(f[f"{run}/{k}"]) for k in fields}) for run in f["runs"].tolist()}


def from_trajectory(rows, msd, meta, groups, molecules, *, run, temperature_K, msd_fit_s=(1e-9, 1e-8)):
    """Convert the results of the trajectory stage (Å, frames) to `Correlations` (SI).

    Shells are summed. Structural G(0) of followed inter pairs: lag-0 sum inside the cut-off R plus the uniform
    liquid beyond it, 4 pi rho / (3 R^3) (specs/trajectory-stage.md, step 3). D of each residue: slope / 6 of a
    straight line through the MSD of each block inside *msd_fit_s*.

    Parameters
    ----------
    rows : dict
        ``(observed group, partner group, "intra" or "inter")`` -> result of `trajectory.dipolar_correlation`;
        all with the same lags, the first lag 0.
    msd : dict
        Residue -> result of `trajectory.msd` of its centres of mass; all with the same lags.
    meta : mapping
        The ``.npz`` written by `trajectory.extract` (``box_A``, ``dt_ps``, ``com_A``).
    groups : dict
        Group name -> (residue, nucleus, atom names of one molecule).
    molecules : dict
        Residue -> number of molecules in the box.
    run : str
        Name of the run.
    temperature_K : float
        Temperature in K.
    msd_fit_s : (float, float)
        Time window of the diffusion fit in s.
    """
    dt_s = float(meta["dt_ps"]) * 1e-12
    lags = next(iter(rows.values()))["lags"]
    if lags[0] != 0 or any(not np.array_equal(r["lags"], lags) for r in rows.values()):
        raise ValueError("every row needs the same lags, starting with lag 0 (for G(0))")
    obs, par, con = (np.array(x) for x in zip(*rows))
    g_A6 = np.stack([r["g_A6"].sum(0) for r in rows.values()])
    r_max_A = np.array([r["r_edges_A"][-1] for r in rows.values()])
    rho_A3 = np.where(con == "inter", [r["partner_density_A3"] for r in rows.values()], np.nan)
    tail_A6 = np.where(np.isfinite(r_max_A), 4 * np.pi * rho_A3 / (3 * r_max_A ** 3), 0.0)

    msd_lags = next(iter(msd.values()))["lags"]
    if set(msd) != set(molecules) or any(not np.array_equal(m["lags"], msd_lags) for m in msd.values()):
        raise ValueError(f"msd needs one result per residue ({', '.join(molecules)}), all with the same lags")
    msd_t_s, msd_m2 = msd_lags * dt_s, np.stack([msd[r]["msd_A2"] for r in molecules]) * 1e-20
    fit = (msd_t_s >= msd_fit_s[0]) & (msd_t_s <= msd_fit_s[1])
    if fit.sum() < 2:
        raise ValueError(f"no two MSD lags inside msd_fit_s = {msd_fit_s} s (lags {msd_t_s[0]:.3g} to {msd_t_s[-1]:.3g} s)")
    D = np.polynomial.polynomial.polyfit(msd_t_s[fit], msd_m2[..., fit].reshape(-1, fit.sum()).T, 1)[1] / 6

    return Correlations(
        run=run, temperature_K=float(temperature_K), estimator="followed",
        box_m=np.asarray(meta["box_A"], float)[:3] * 1e-10, run_s=len(meta["com_A"]) * dt_s,
        t_s=lags * dt_s, g_m6=g_A6 * 1e60, g0_m6=(g_A6[..., 0] + tail_A6[:, None]) * 1e60,
        **_rows(obs, par, con, groups), partner_density_m3=rho_A3 * 1e30, r_max_m=r_max_A * 1e-10,
        **_groups(groups, molecules), diffusion_m2_s=D.reshape(msd_m2.shape[:2]), msd_t_s=msd_t_s, msd_m2=msd_m2,
        provenance=f"md2nmrdp {__version__} trajectory stage, estimator followed, shells summed, G(0) = lag-0 sum + "
                   f"uniform liquid beyond r_max, D from the MSD slope over {msd_fit_s[0]:g} to {msd_fit_s[1]:g} s")


_INTER = re.compile(r"inter_([A-Z])([A-Z])_([a-z]+)_(\d+)_major\.dat")
_INTRA = re.compile(r"intra_([A-Z])([A-Z])_([a-z]+)_(\w+)_total\.dat")


def read_tables(directory, groups, molecules, *, run, temperature_K, box_m, run_s, diffusion_m2_s):
    """Read the 2023 MDorado G2 tables of one run (time in ps, G in Å^-6) into `Correlations` (SI).

    Read: ``inter_<IS>_<res res>_<reference residue>_major.dat`` (weighted sum over the observed groups of one
    reference molecule, minimum image at every frame; each reference molecule is one block; observed and
    partner ``"all"``) and ``intra_<IS>_<res>_<atom>_total.dat`` (one observed group, named by one of its atoms,
    multiplied by its fraction of the spins of the nucleus; divided by it here; one block). Residues are named
    in the file names by the first three letters of their key in *molecules* (``cat``, ``ani``). Other files
    are ignored. The table is averaged onto a log-time grid of `PER_DECADE` points per decade (each early
    point is kept on its own, G(0) exactly).

    Parameters
    ----------
    directory : str or Path
        Folder of one run, e.g. ``g2_inter``.
    groups : dict
        Group name -> (residue, nucleus, atom names of one molecule).
    molecules : dict
        Residue -> number of molecules in the box.
    run : str
        Name of the run.
    temperature_K : float
        Temperature in K.
    box_m : array_like
        Box lengths in m (from the trajectory, not from an input file of the run).
    run_s : float
        Length of the run in s.
    diffusion_m2_s : dict
        Residue -> self-diffusion coefficient in m^2/s, or nan.

    Raises
    ------
    ValueError
        No table in *directory*; a residue, nucleus or atom of a file name that *groups* does not know;
        tables with different time steps.
    """
    directory = Path(directory)
    tags = {r[:3]: r for r in molecules}
    inter, intra = {}, {}
    for f in sorted(directory.glob("*.dat")):
        if m := _INTER.fullmatch(f.name):
            inter.setdefault(m.groups()[:3], []).append((int(m[4]), f))
        elif m := _INTRA.fullmatch(f.name):
            intra[m.groups()] = f
    if not inter and not intra:
        raise ValueError(f"{directory}: no G2 tables (inter_*_major.dat, intra_*_total.dat)")

    def residue(tag, f):
        if tag not in tags:
            raise ValueError(f"{f}: residue {tag!r} is not one of {', '.join(tags)} (first letters of {', '.join(tags.values())})")
        return tags[tag]

    def spins(res, nucleus, f):
        sel = {n: len(a) for n, (r, nuc, a) in groups.items() if r == res and nuc == nucleus}
        if not sel:
            raise ValueError(f"{f}: residue {res} has no {nucleus} group in groups")
        return sel

    keys, tables, fraction, rho = [], [], [], []
    box_m = np.broadcast_to(np.asarray(box_m, float), 3).copy()
    V_m3 = float(np.prod(box_m))
    for (i, s, tag), files in inter.items():
        res_i, res_s = residue(tag[:3], files[0][1]), residue(tag[3:], files[0][1])
        spins(res_i, i, files[0][1])
        n_s = sum(spins(res_s, s, files[0][1]).values()) * (molecules[res_s] - (res_i == res_s))
        keys.append(("all", "all", "inter", res_i, res_s, f"{i}-{s}"))
        tables.append([f for _, f in sorted(files)])
        fraction.append(1.0)
        rho.append(n_s / V_m3)
    for (i, s, tag, atom), f in intra.items():
        res = residue(tag, f)
        obs = [n for n, (r, nuc, a) in groups.items() if r == res and nuc == i and atom in a]
        if not obs:
            raise ValueError(f"{f}: atom {atom} is in no {i} group of residue {res}")
        own, partners = spins(res, i, f), spins(res, s, f)
        keys.append((obs[0], next(iter(partners)) if len(partners) == 1 else "all", "intra", res, res, f"{i}-{s}"))
        tables.append([f])
        fraction.append(own[obs[0]] / sum(own.values()))
        rho.append(np.nan)

    data = [[np.loadtxt(f, usecols=(0, 1), unpack=True) for f in fs] for fs in tables]
    t_ps = min((t for row in data for t, _ in row), key=len)
    for row, fs in zip(data, tables):
        for (t, _), f in zip(row, fs):
            if not np.allclose(t[:len(t_ps)], t_ps, rtol=1e-6, atol=1e-9):
                raise ValueError(f"{f}: time axis differs from the other tables of {directory}")
    lengths = {len(t) for row in data for t, _ in row}
    note = f"; tables cut to the shortest ({len(t_ps)} of {max(lengths)} rows)" if len(lengths) > 1 else ""
    g = np.full((len(keys), max(map(len, data)), len(t_ps)), np.nan)
    for k, row in enumerate(data):
        for b, (_, y) in enumerate(row):
            g[k, b] = y[:len(t_ps)] / fraction[k]
    t_ps, g = _log_bins(t_ps, g)
    obs, par, con, res_o, res_p, nuc = (np.array(x) for x in zip(*keys))
    D = np.array([[diffusion_m2_s.get(r, np.nan)] for r in molecules], float)
    return Correlations(
        run=run, temperature_K=float(temperature_K), estimator="minimum-image",
        box_m=box_m, run_s=float(run_s),
        t_s=t_ps * 1e-12, g_m6=g * 1e60, g0_m6=g[..., 0] * 1e60,
        observed=obs, partner=par, observed_residue=res_o, partner_residue=res_p, contribution=con, nuclei=nuc,
        partner_density_m3=np.array(rho), r_max_m=np.full(len(keys), np.nan),
        **_groups(groups, molecules), diffusion_m2_s=D, msd_t_s=np.zeros(0), msd_m2=np.zeros((len(D), 1, 0)),
        provenance=f"2023 MDorado tables {directory}: minimum image at every frame, inter per reference molecule "
                   f"(blocks), intra divided by the group fraction; averaged onto {PER_DECADE} points per decade"
                   + note)


def _rows(obs, par, con, groups):
    """Row descriptors of resolved rows: residues and nuclei from the group table."""
    if unknown := {*obs, *par} - set(groups):
        raise ValueError(f"groups {', '.join(sorted(unknown))} are not in groups ({', '.join(groups)})")
    return dict(observed=obs, partner=par, contribution=con,
                observed_residue=np.array([groups[g][0] for g in obs]),
                partner_residue=np.array([groups[g][0] for g in par]),
                nuclei=np.array([f"{groups[a][1]}-{groups[b][1]}" for a, b in zip(obs, par)]))


def _groups(groups, molecules):
    """Group table: names, residue, nucleus and number of spins in the box."""
    return dict(groups=np.array(list(groups)), group_residue=np.array([r for r, _, _ in groups.values()]),
                group_nucleus=np.array([n for _, n, _ in groups.values()]),
                group_spins=np.array([len(a) * molecules[r] for r, _, a in groups.values()]),
                residues=np.array(list(molecules)))


def _log_bins(t, g):
    """Average t and g[..., time] over bins of equal width in log(index); early points stay single."""
    n = len(t)
    edges = np.unique(np.r_[0, np.geomspace(1, n, int(PER_DECADE * np.log10(n)) + 1).astype(int), n])
    width = np.diff(edges)
    return np.add.reduceat(t, edges[:-1]) / width, np.add.reduceat(g, edges[:-1], axis=-1) / width


def _value(a):
    """A 0-d array back to a Python str or float; other arrays unchanged."""
    return a.item() if a.ndim == 0 else a
