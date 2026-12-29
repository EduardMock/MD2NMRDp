"""NMRD profiles: the user-level calls `NMRD` (one analysis, declared by its config file) and `Profile`.

``NMRD(config).compute(temperature=T)`` runs the trajectory stage of one temperature and writes
``<root>/<T>K/nmrd.npz`` (all runs of the config in one file, `correlation.save`). ``NMRD(config).run()`` turns
these files into a `Profile`: R1 per temperature, nucleus, observed group, partner group and contribution, on
the field grid of the config.

Method (specs/hwang-freed-correction.md): G^n = G_MD / G(0) with the structural G(0); J^n = J^n_model +
int_0^t_max (G^n_MD - G^n_model) cos(omega t) dt (Paschek 2024 eqs. 32, 36, 39-43). Inter: Hwang-Freed model with
d from G(0) and the partner density, D' = D_i + D_j from the MSD of the same box; ``minimum-image`` tables are
multiplied by the box factor s(u) and used up to min(t_tr, run/4), ``followed`` tables are compared with the exact
function of pairs that start inside R and used up to run/4. Intra: KWW fitted in the window of
``correction.kww_fit_ps``; the difference is integrated up to the end of that window (t*, P eq. 45). R1 from
`spectral.relaxation_rate`; group rates combine as in specs/equivalent-groups.md.

Master curve (``correction.master_curve``, finding A2): the inter difference function is one function of the
reduced time u = D't/d^2. An inter row that is not converged (and not in ``accept_unconverged``) keeps its own data up
to its t_max and takes the mean curve of the master temperatures beyond; its error adds the standard deviation of the
result over the master curves, each used alone. Intra rows keep their own data. `Profile.at` and
`Profile.with_diffusion` use the same curves in u.

Fields: ``fields_MHz`` of the config is the Larmor frequency of the observed nucleus; each nucleus has its own
axis (PLAN.md decision 5), so a 19F profile at 10 MHz is at the field where 19F resonates at 10 MHz.
"""
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from . import __version__, hwang_freed
from .constants import GAMMA_RAD_S_T, KB
from .correlation import from_trajectory, load, save
from .io import load_config, run_directories
from .spectral import cosine_transform, kww, kww_correlation_time_s, kww_spectral_density, relaxation_rate

BOX_TOLERANCE = 5e-4      # runs of one temperature: largest relative difference of the box lengths
PLATEAU_TOLERANCE = 0.02  # change of the difference integral between t_max/2 and t_max, relative to tau
MIN_RUN = 20              # shortest run in units of d^2/D'
TARGET_RUN = (100, 250)   # run plan() asks for, in units of d^2/D' (A7; Tony 2026 uses 114 to 254)
CUTOFF_A = 15.0           # cut-off R of the followed pairs in compute (at most L/2)
YEH_HUMMER_XI = 2.837297  # Paschek 2024 eq. 31
TOPOLOGIES = ("psf", "tpr", "prmtop", "parm7", "data", "pdb", "gro")   # in this order of preference
TRAJECTORIES = ("dcd", "xtc", "trr", "nc", "lammpstrj")
SELECT = {"nucleus": "nucleus", "temperature": "temperature_K", "contribution": "contribution", "pair": "pair",
          "group": "group", "partner": "partner"}
SPLITS = ("contribution", "pair", "group", "partner")
TERMS = ("temperature_K", "nucleus", "partner_nucleus", "pair", "group", "partner", "contribution", "residue",
         "partner_residue", "provenance")
KEY = ("pair", "group", "partner", "residue", "partner_residue")   # one difference function each (inter)
U = np.r_[0, np.geomspace(1e-6, 1e3, 901)]   # reduced time u = D't/d^2 of the stored difference functions


class BoxMismatchError(ValueError):
    """Runs of one temperature were simulated in different boxes."""


class RunGapError(ValueError):
    """The used windows of the runs of one temperature leave a gap in time."""


class NotConvergedError(ValueError):
    """The difference function has not reached its plateau, or the run is too short."""


class GroupError(ValueError):
    """A split by group that the tables do not hold."""


class NMRD:
    """One NMRD analysis, declared by its config file (PLAN.md section 2).

    Parameters
    ----------
    config : str or Path
        The config file (``nmrd.yaml``), checked by `io.load_config`.
    """

    def __init__(self, config):
        self.config = load_config(config)

    def groups(self):
        """Return the symmetry-equivalent groups of the spins as a printable `Table` (residue, group, nucleus,
        spins per molecule, atoms). Found from the bonds of the topology under ``root``; the ``groups`` of the
        config replace the detection for their residue."""
        root = self.config["root"]
        first = root / f"{self.config['temperatures'][0]:g}K" / self.config["runs"][0]
        try:                                            # the topology compute uses: the one that fits the trajectory
            u = _universe([first, root], first)
        except FileNotFoundError:                       # no trajectory yet (planning)
            u = _universe([root, first] if first.is_dir() else [root])
        groups, _ = self._groups(u)
        return Table({"residue": [r for r, _, _ in groups.values()], "group": list(groups),
                      "nucleus": [n for _, n, _ in groups.values()], "spins": [len(a) for _, _, a in groups.values()],
                      "atoms": [" ".join(a) if len(a) < 4 else f"{a[0]} ... {a[-1]}" for _, _, a in groups.values()]})

    def compute(self, temperature=None, task=None):
        """Run the trajectory stage of one temperature and write ``<root>/<T>K/nmrd.npz``.

        For each run of the config: unwrapped positions (written to a temporary folder in the current
        directory, the scratch of the job), G(t) of every pair of groups (intra; inter with followed pairs inside
        min(15 Å, L/2)) on all CPUs of the job, the MSD of the centres of mass; then `correlation.from_trajectory`.
        A ``correction.msd_fit_ns`` the run cannot cover raises before the correlator. Topology and
        trajectory files are found in ``<root>/<T>K/<run>/`` (or one folder below), the topology also in ``root``;
        the first topology with as many atoms as the trajectory is used. The workers are new processes that
        import the calling script: call compute under ``if __name__ == "__main__":``.

        Parameters
        ----------
        temperature : float, optional
            Temperature in K, one of the config.
        task : int, optional
            Index into the temperatures of the config instead (Slurm array task).

        Returns
        -------
        Path
            The file written.
        """
        T = self._temperature(temperature, task)
        runs = []
        for run, folder in run_directories(self.config, T).items():
            u = _universe([folder, self.config["root"]], folder)
            groups, molecules = self._groups(u)
            runs.append(_trajectory_stage(u, groups, molecules, self.config, run, T))
        path = self._file(T)
        save(path, runs)
        return path

    def run(self):
        """Compute the profiles of all temperatures, pairs and fields of the config.

        Returns
        -------
        Profile

        Raises
        ------
        BoxMismatchError, RunGapError, NotConvergedError
            The checks of specs/hwang-freed-correction.md (runs, time regimes and convergence), with the reason
            and the remedy in the message.
        """
        f = self.config["fields_MHz"]
        frequency_MHz = np.geomspace(f["min"], f["max"], int(f["n"]))
        rows, groups = [], None
        for T in self.config["temperatures"]:
            path = self._file(T)
            if not path.exists():
                raise FileNotFoundError(f"{T:g} K: no {path}. Run nmrd.compute(temperature={T:g}) first.")
            new, ref = _analyse(load(path), self.config, T)
            rows += new
            groups = groups or {"group": ref.groups, "nucleus": ref.group_nucleus, "residue": ref.group_residue,
                                "spins": ref.group_spins}
        for r in rows:
            r["dg_u"] = _reduced(r) if _transferable(r) else np.full(len(U), np.nan)
        master_K = np.array(self.config["correction"]["master_curve"] or [], float)
        curves = _master([_key(r) for r in rows], [r["temperature_K"] for r in rows], [r["dg_u"] for r in rows],
                         master_K)
        for r in rows:
            if r["converged"] == "no":
                if _key(r) not in curves:
                    raise ValueError(f"{r['pair']} inter {r['group']}->{r['partner']} at {r['temperature_K']:g} K: "
                                     "no row of this pair of groups at the master_curve temperatures")
                _transfer(r, curves[_key(r)], master_K)
        rates = [_rate(r, frequency_MHz) for r in rows]
        terms = {k: np.array([r[k] for r in rows]) for k in TERMS}
        return Profile(frequency_MHz, np.array([a for a, _ in rates]), np.array([b for _, b in rates]), terms, groups,
                       _corrections(rows), difference={"dg": np.array([r["dg_u"] for r in rows]), "master_K": master_K})

    def plan(self):
        """Return the run length, frame spacing and box of each temperature as a printable `Table`, with a status.

        d and D' = D_i + D_j come from ``<root>/<T>K/nmrd.npz`` (the inter pair with the largest d^2/D'), else from
        ``estimates`` of the config; run length, frame spacing and box from that file, else from the trajectory
        headers in ``<root>/<T>K/<run>/``. Rule (specs/hwang-freed-correction.md, finding A7): the run should cover
        100 to 250 times d^2/D'; below 20 times `run` refuses it (status "use master_curve").

        Returns
        -------
        Table
            T/K, d2/D' / ns, run needed / ns, run found / ns, frames every / ps, box / nm, status.
        """
        estimates = self.config["estimates"]
        out = {k: [] for k in ("T/K", "d2/D' / ns", "run needed / ns", "run found / ns", "frames every / ps",
                               "box / nm", "status")}
        for T in self.config["temperatures"]:
            d, D, run_s, dt_s, box_m = self._sampled(T)
            d = d if np.isfinite(d) else estimates.get("d_nm", np.nan) * 1e-9
            D = D if np.isfinite(D) else estimates["D_inter_m2_s"].get(float(T), np.nan)
            x = d**2 / D
            if missing := [k for k, v in (("estimates.d_nm", d), (f"estimates.D_inter_m2_s at {T:g} K", D))
                           if not np.isfinite(v)]:
                status = "give " + " and ".join(missing)
            elif not np.isfinite(run_s):
                status = "no run"
            elif run_s >= TARGET_RUN[0] * x:
                status = "ok"
            elif run_s >= MIN_RUN * x:
                status = f"short by {100 * (1 - run_s / (TARGET_RUN[0] * x)):.0f} %"
            else:
                status = "use master_curve"
            needed = " to ".join(f"{float(f'{k * x * 1e9:.2g}'):g}" for k in TARGET_RUN) if np.isfinite(x) else "-"
            for key, v in zip(out, (float(T), x * 1e9, needed, run_s * 1e9, dt_s * 1e12, box_m * 1e9, status)):
                out[key].append(v)
        return Table(out)

    def _sampled(self, T):
        """d in m, D' in m^2/s, run length in s, frame spacing in s and box length in m of temperature *T*: from its
        file, else (run, spacing, box) from the trajectory headers of its runs; nan where unknown."""
        runs = self.config["runs"]
        if self._file(T).exists() and (found := [c for r, c in load(self._file(T)).items() if r in runs]):
            ref = max(found, key=lambda c: c.run_s)
            D_self = {r: np.nanmean(v) if np.isfinite(v).any() else np.nan
                      for r, v in zip(ref.residues.tolist(), ref.diffusion_m2_s)}
            inter = [(_distance(ref, n)[1], D_self[ref.observed_residue[n]] + D_self[ref.partner_residue[n]])
                     for n, pair in enumerate(ref.nuclei) if ref.contribution[n] == "inter" and pair in self.config["pairs"]]
            d, D = max(inter, key=lambda p: (np.nan_to_num(p[0]**2 / p[1], nan=-1.0), p[0]), default=(np.nan, np.nan))
            return d, D, ref.run_s, min(c.t_s[1] for c in found), ref.box_m.min()
        sampled = []
        for run in runs:
            folder = self.config["root"] / f"{T:g}K" / run
            try:
                tr = _universe([folder, self.config["root"]], folder).trajectory
            except FileNotFoundError:
                continue
            box = tr.ts.dimensions[:3].min() * 1e-10 if tr.ts.dimensions is not None else np.nan
            sampled.append((tr.n_frames * tr.dt * 1e-12, tr.dt * 1e-12, box))
        if not sampled:
            return (np.nan,) * 5
        run_s, _, box_m = max(sampled)
        return np.nan, np.nan, run_s, min(s[1] for s in sampled), box_m

    def _temperature(self, temperature, task):
        temperatures = self.config["temperatures"]
        if temperature is None:
            if task is None:
                raise ValueError("give temperature=... (K) or task=... (index into temperatures)")
            return temperatures[task]
        if temperature not in temperatures:
            raise ValueError(f"temperature {temperature}: not in the config; valid: {temperatures}")
        return temperature

    def _file(self, T):
        return self.config["root"] / f"{T:g}K" / "nmrd.npz"

    def _groups(self, u):
        """Return groups (name -> (residue key, nucleus, atom names)) and molecules (residue key -> count)."""
        from .system import _elements, equivalent_groups

        nuclei = sorted({n for p in self.config["pairs"] for n in p.split("-")})
        declared = self.config["groups"] or {}
        if unknown := set(declared) - set(self.config["residues"]):
            raise ValueError(f"groups: {', '.join(unknown)} not in residues ({', '.join(self.config['residues'])})")
        groups, molecules = {}, {}
        for key, resname in self.config["residues"].items():
            residues = u.select_atoms(f"resname {resname}").residues
            if not len(residues):
                raise ValueError(f"residues: no residue {resname} ({key}) in the topology; found "
                                 f"{', '.join(sorted(set(u.residues.resnames)))}")
            molecules[key] = len(residues)
            for name, index in equivalent_groups(residues[0].atoms, nuclei, declared.get(key)).items():
                atoms = u.atoms[index]
                groups[name if name not in groups else f"{name}-{key}"] = (key, _elements(atoms)[0][0],
                                                                           tuple(atoms.names))
        return groups, molecules


class Profile:
    """R1 per temperature, nucleus, observed group, partner group and contribution, on one frequency axis.

    Each term is the rate of the spins of one observed group (or of all spins of its nucleus in its residue,
    ``"all"``) caused by one partner group (or ``"all"``). The rate of a selection is the population-weighted sum
    of its terms (specs/equivalent-groups.md): R1 = sum (N_a / N) R1_term, N the spins of the observed groups
    (all groups of the nucleus, or those chosen with ``sel(group=...)``).
    """

    def __init__(self, frequency_MHz, R1_per_s, R1_err_per_s, terms, groups, corrections, observed=None,
                 difference=None):
        self.field_MHz = frequency_MHz          # Larmor frequency of the observed nucleus
        self._R1, self._err, self.terms, self.groups_table = R1_per_s, R1_err_per_s, terms, groups
        self._corrections, self._observed = corrections, observed
        self._difference = difference           # dg[corrections row, U] of the inter rows, master_K

    def __repr__(self):
        return (f"Profile: nuclei {', '.join(self.nuclei)}, {', '.join(f'{T:g}' for T in self.temperatures_K)} K, "
                f"{len(self._R1)} terms, {len(self.field_MHz)} fields {self.field_MHz[0]:g} to {self.field_MHz[-1]:g} MHz")

    @property
    def nuclei(self):
        return sorted(set(self.terms["nucleus"].tolist()))

    @property
    def temperatures_K(self):
        return sorted(set(self.terms["temperature_K"].tolist()))

    @property
    def R1_per_s(self):
        """R1 of the selection in s^-1 on `field_MHz` (needs one nucleus and one temperature)."""
        return self._weights() @ self._R1

    @property
    def R1_err_per_s(self):
        """Standard error of `R1_per_s` from the blocks, s^-1; terms with one block (2023 intra tables) add none."""
        e = self._weights()[:, None] * self._err
        return np.where(np.isnan(e).all(0), np.nan, np.sqrt(np.nansum(e**2, 0)))

    @property
    def provenance(self):
        """Pair, runs, box, estimator, cut-off, G(0), model, t_max and convergence of each term."""
        return "\n".join(dict.fromkeys(self.terms["provenance"].tolist()))

    def sel(self, **selection):
        """Select terms: ``nucleus``, ``temperature`` (K), ``contribution`` ("intra", "inter"), ``pair`` ("H-F"),
        ``group`` (observed group: its rate) and ``partner`` (partner group).

        Raises
        ------
        ValueError
            An unknown key or value (the message lists the valid ones), or nothing selected.
        GroupError
            ``group`` or ``partner`` where the tables hold only the sum over the groups.
        """
        if unknown := set(selection) - set(SELECT):
            raise ValueError(f"sel: unknown {', '.join(unknown)}; valid: {', '.join(SELECT)}")
        t, g = self.terms, self.groups_table
        mask = np.ones(len(self._R1), bool)
        for key, value in selection.items():
            valid = sorted(set((g["group"] if key in ("group", "partner") else t[SELECT[key]]).tolist()))
            if value not in valid:
                raise ValueError(f"{key}={value!r}: valid are {', '.join(map(str, valid))}")
            if key not in ("group", "partner"):
                mask &= t[SELECT[key]] == value
        observed = self._observed
        for key, nucleus, residue in (("group", "nucleus", "residue"), ("partner", "partner_nucleus", "partner_residue")):
            if key in selection:
                k = g["group"].tolist().index(selection[key])
                same = mask & (t[nucleus] == g["nucleus"][k]) & (t[residue] == g["residue"][k])
                _resolved(t[key][same], t["contribution"][same], key)
                mask &= t[key] == selection[key]
                observed = [selection[key]] if key == "group" else observed
        if not mask.any():
            raise ValueError(f"sel({', '.join(f'{k}={v!r}' for k, v in selection.items())}): no rate in this selection")
        return Profile(self.field_MHz, self._R1[mask], self._err[mask], {k: v[mask] for k, v in t.items()}, g,
                       self._corrections, observed, self._difference)

    def table(self, split=None):
        """Return field, R1 in s^-1 (total and its error) and, with *split*, the part of each
        ``"contribution"``, ``"pair"``, ``"group"`` (observed groups) or ``"partner"`` (partner groups); the
        parts add up to the total."""
        out = Table({"field/MHz": self.field_MHz})
        w = self._weights()
        if split is not None:
            if split not in SPLITS:
                raise ValueError(f"split={split!r}: valid are {', '.join(SPLITS)}")
            col = self.terms[split]
            if split in ("group", "partner"):
                _resolved(col, self.terms["contribution"], split)
            for part in dict.fromkeys(col.tolist()):
                out[part] = w[col == part] @ self._R1[col == part]
        out["total"], out["error"] = self.R1_per_s, self.R1_err_per_s
        return out

    def corrections(self, **selection):
        """Return the corrections of each pair of groups and temperature (`Corrections`); select with
        ``pair``, ``temperature``, ``contribution``, ``group``, ``partner``."""
        keys = {"temperature": "T/K", "pair": "pair", "contribution": "contribution", "group": "group",
                "partner": "partner"}
        if unknown := set(selection) - set(keys):
            raise ValueError(f"corrections: unknown {', '.join(unknown)}; valid: {', '.join(keys)}")
        c = self._corrections
        mask = np.ones(len(c["pair"]), bool)
        for key, value in selection.items():
            mask &= c[keys[key]] == value
        return Corrections({k: v[mask] for k, v in c.items()})

    def plot(self, experiment=None):
        """Plot R1 of each nucleus on its own frequency axis, with the measured `FFC` *experiment* if given;
        return the matplotlib figure."""
        from .plotting import profiles
        return profiles(self, experiment)

    def compare(self, experiment):
        """Return the residuals against the measured `FFC` *experiment* and one scaling factor per nucleus and
        temperature (`experiment.Comparison`; its ``fit`` states the fit)."""
        from .experiment import compare
        return compare(self, experiment)

    def diffusion(self):
        """Return D' = D_i + D_j of each inter term from the low-field slope of R1, next to D' from the MSD.

        R1 = R1(0) - s sqrt(omega) is fitted over the lowest decade of the fields. With J^n = tau -
        (sqrt(2)/6) d^3 D'^(-3/2) sqrt(omega) (Paschek 2024 eq. 24) and R1(0) = G(0) tau k_0:
        D'^(3/2) = (sqrt(2)/6) d^3 k_s R1(0) / (s tau k_0), k_0 and k_s the factors of `relaxation_rate` for J = 1
        and J = sqrt(omega). The Hwang-Freed correction gives the slope of the model, so the ratio shows how well the
        sqrt(omega) analysis of a measured profile recovers D' in this field range.

        Returns
        -------
        Table
            T/K, pair, group, partner, D'_NMRD and D'_MSD in 1e-11 m^2/s, their ratio.
        """
        c = self._corrections
        if len(c["pair"]) != len(self._R1):
            raise ValueError("diffusion() needs the whole profile (the corrections of all its terms), not a selection")
        low = self.field_MHz <= 10 * self.field_MHz[0]
        if low.sum() < 3:
            raise ValueError(f"fields_MHz: fewer than 3 fields between {self.field_MHz[0]:g} and "
                             f"{10 * self.field_MHz[0]:g} MHz for the low-field slope")
        inter = np.flatnonzero(c["contribution"] == "inter")
        slope, R1_0 = np.polyfit(np.sqrt(2 * np.pi * self.field_MHz[low] * 1e6), self._R1[inter][:, low].T, 1)

        def k(J, pair):
            I, S = pair.split("-")
            return relaxation_rate(J, I, S, 1 / GAMMA_RAD_S_T[I])               # omega_I = 1 rad/s
        k_ratio = np.array([k(np.sqrt, p) / k(np.ones_like, p) for p in c["pair"][inter]])
        d_m, tau_s = c["d/nm"][inter] * 1e-9, c["tau/ps"][inter] * 1e-12
        with np.errstate(invalid="ignore"):
            D = (np.sqrt(2) / 6 * d_m**3 * k_ratio * R1_0 / (-slope * tau_s)) ** (2 / 3)
        D_msd = c["D'/1e-11 m2/s"][inter]
        return Table({"T/K": c["T/K"][inter], "pair": c["pair"][inter], "group": c["group"][inter],
                      "partner": c["partner"][inter], "D'_NMRD/1e-11 m2/s": D * 1e11, "D'_MSD/1e-11 m2/s": D_msd,
                      "ratio": D * 1e11 / D_msd})

    def at(self, temperature):
        """Return the profile at a *temperature* in K that was not simulated, from the master curve (WP12).

        Inter (Hwang-Freed): d and the partner density (from G(0) d^3, P eqs. 10-13) linear in T, ln D' linear in
        1/T, between the two simulated neighbours; the difference function is the master curve of
        ``correction.master_curve`` in reduced time u = D't/d^2 (finding A2); its error is the spread over the master
        temperatures (`_transfer`). Other terms (intra, plain transform): ln R1 and ln tau linear in 1/T between
        the neighbours, errors linear. ``converged`` says "transferred" or "interpolated"; so does the provenance.

        Raises
        ------
        ValueError
            No master curve in the profile, a simulated temperature, or one outside the simulated range.
        """
        c, diff = self._whole("at()")
        if diff is None or not len(diff["master_K"]):
            raise ValueError("at() needs correction.master_curve: [converged temperatures] in the config")
        Ts, T = np.array(self.temperatures_K), float(temperature)
        if T in Ts:
            raise ValueError(f"at({T:g}): {T:g} K was simulated; use sel(temperature={T:g})")
        if not Ts[0] < T < Ts[-1]:
            raise ValueError(f"at({T:g}): outside the simulated range {Ts[0]:g} to {Ts[-1]:g} K (no extrapolation)")
        lo, hi = Ts[Ts < T].max(), Ts[Ts > T].min()
        x, y = (T - lo) / (hi - lo), (1 / T - 1 / lo) / (1 / hi - 1 / lo)

        def between(a, b, w, log=False):
            return np.exp(np.log(a) + w * (np.log(b) - np.log(a))) if log else a + w * (b - a)
        keys = list(zip(*(self.terms[k].tolist() for k in ("contribution", *KEY))))
        curves = _master([k[1:] for k in keys], c["T/K"], diff["dg"], diff["master_K"])
        upper = {keys[j]: j for j in np.flatnonzero(c["T/K"] == hi)}
        R1, err, terms, corr, dg = [], [], [], [], []
        for i in np.flatnonzero(c["T/K"] == lo):
            if (j := upper.get(keys[i])) is None:
                raise ValueError(f"at({T:g}): {keys[i][1]} {keys[i][0]} {keys[i][2]}->{keys[i][3]} has no row at {hi:g} K")
            row = {k: v[i] if v.dtype.kind in "US" else np.nan for k, v in c.items()} | {
                "T/K": T, "tau/ps": between(c["tau/ps"][i], c["tau/ps"][j], y, True),
                "error/ps": between(c["error/ps"][i], c["error/ps"][j], y), "converged": "interpolated"}
            note = f"INTERPOLATED: ln R1 and ln tau linear in 1/T between {lo:g} and {hi:g} K"
            g = np.full(len(U), np.nan)
            if c["contribution"][i] == "inter" and c["model"][i] == "hwang-freed":
                d = between(c["d/nm"][i], c["d/nm"][j], x) * 1e-9
                n = between(*(c["G0/nm-6"][[i, j]] * c["d/nm"][[i, j]]**3), x)        # 4 pi rho / 3 in nm^-3
                D, D_model = (between(c[k][i], c[k][j], y, True) * 1e-11
                              for k in ("D'/1e-11 m2/s", "D'model/1e-11 m2/s"))
                r = dict(G0=n / (d * 1e9)**3 * 1e54, d=d, D=D, tau_model=4 / 9 * d**2 / D_model,     # P eq. 23
                         J_model=_hwang_freed_J(d, D_model), nucleus=self.terms["nucleus"][i],
                         partner_nucleus=self.terms["partner_nucleus"][i])
                _transfer(r, curves[keys[i][1:]], diff["master_K"])
                a, b = _rate(r, self.field_MHz)
                row |= {"G0/nm-6": r["G0"] * 1e-54, "d/nm": d * 1e9, "D'/1e-11 m2/s": D * 1e11,
                        "D'model/1e-11 m2/s": D_model * 1e11, "tau_model/ps": r["tau_model"] * 1e12,
                        "dtau/ps": r["dtau"] * 1e12, "tau/ps": r["tau"] * 1e12, "error/ps": r["tau_err"] * 1e12,
                        "f_ecc": r["tau_model"] / r["tau"], "converged": "transferred"}
                note = (r["provenance"][3:] + f"; d and rho linear in T, ln D' linear in 1/T between {lo:g} and "
                        f"{hi:g} K")
                g = r["dg_u"]
            else:
                a = between(self._R1[i], self._R1[j], y, True)
                b = between(self._err[i], self._err[j], y)
            R1.append(a)
            err.append(b)
            dg.append(g)
            corr.append(row)
            terms.append({k: v[i] for k, v in self.terms.items()} | {
                "temperature_K": T, "provenance": f"{keys[i][1]} {keys[i][0]} {keys[i][2]}->{keys[i][3]} | {T:g} K | "
                                                  + note})
        return Profile(self.field_MHz, np.array(R1), np.array(err),
                       {k: np.array([t[k] for t in terms]) for k in terms[0]},
                       self.groups_table, {k: np.array([r[k] for r in corr]) for k in c},
                       difference={"dg": np.array(dg), "master_K": diff["master_K"]})

    def with_diffusion(self, diffusion_m2_s):
        """Return the profile with measured self-diffusion coefficients, ``{residue: {T: D in m^2/s}}``.

        Each inter (Hwang-Freed) term takes D' = D_i + D_j of its two residues, in the model part and in the time
        axis of its own difference function, which is a function of u = D't/d^2 (finding A2); d and G(0) stay
        those of the simulation. Intra terms are unchanged. Only temperatures with a D of every residue are kept.
        Each term keeps its relative error.

        Raises
        ------
        ValueError
            Not a mapping, an unknown residue (the message lists the valid ones), or no temperature with a D of every
            residue.
        """
        c, diff = self._whole("with_diffusion()")
        residues = sorted(set(self.terms["residue"].tolist()) | set(self.terms["partner_residue"].tolist()))
        if not isinstance(diffusion_m2_s, dict) or not all(isinstance(v, dict) for v in diffusion_m2_s.values()):
            raise ValueError(f"with_diffusion: give {{residue: {{T: D in m^2/s}}}}; residues: {', '.join(residues)}")
        if unknown := set(diffusion_m2_s) - set(residues):
            raise ValueError(f"with_diffusion: unknown residue {', '.join(map(str, unknown))}; valid: {', '.join(residues)}")
        D_meas = {r: {float(T): float(D) for T, D in v.items()} for r, v in diffusion_m2_s.items()}
        temps = [T for T in self.temperatures_K if all(T in D_meas.get(r, {}) for r in residues)]
        if not temps:
            raise ValueError(f"with_diffusion: no simulated temperature ({', '.join(f'{T:g}' for T in self.temperatures_K)}"
                             f" K) has a D of every residue ({', '.join(residues)})")
        keep = np.isin(c["T/K"], temps)
        R1, err, c = self._R1.copy(), self._err.copy(), {k: v.copy() for k, v in c.items()}
        prov = self.terms["provenance"].tolist()
        for i in np.flatnonzero(keep & (c["contribution"] == "inter") & (c["model"] == "hwang-freed")):
            T, d = c["T/K"][i], c["d/nm"][i] * 1e-9
            D = sum(D_meas[self.terms[k][i]][T] for k in ("residue", "partner_residue"))
            D_model = D + (c["D'model/1e-11 m2/s"][i] - c["D'/1e-11 m2/s"][i]) * 1e-11   # Yeh-Hummer shift kept
            r = dict(G0=c["G0/nm-6"][i] * 1e54, tau_model=4 / 9 * d**2 / D_model, J_model=_hwang_freed_J(d, D_model),
                     nucleus=self.terms["nucleus"][i], partner_nucleus=self.terms["partner_nucleus"][i])
            _difference(r, U * d**2 / D, np.nan_to_num(diff["dg"][i])[None])
            R1[i], _ = _rate(r, self.field_MHz)
            err[i] = self._err[i] * R1[i] / self._R1[i]
            scale = r["tau"] / (c["tau/ps"][i] * 1e-12)
            c["D'/1e-11 m2/s"][i], c["D'model/1e-11 m2/s"][i] = D * 1e11, D_model * 1e11
            c["tau_model/ps"][i], c["dtau/ps"][i], c["tau/ps"][i] = (r[k] * 1e12 for k in ("tau_model", "dtau", "tau"))
            c["error/ps"][i] *= scale
            c["f_ecc"][i] = r["tau_model"] / r["tau"]
            c["run/(d2/D')"][i] *= D / (self._corrections["D'/1e-11 m2/s"][i] * 1e-11)
            prov[i] += f" | D' {D:.4g} m2/s from measured self-diffusion (with_diffusion)"
        terms = {k: v[keep] for k, v in self.terms.items()} | {"provenance": np.array(prov)[keep]}
        return Profile(self.field_MHz, R1[keep], err[keep], terms, self.groups_table, {k: v[keep] for k, v in c.items()},
                       difference={"dg": diff["dg"][keep], "master_K": diff["master_K"]})

    def _whole(self, call):
        """Corrections and difference functions; refuse a selection (they need every term)."""
        if len(self._corrections["pair"]) != len(self._R1):
            raise ValueError(f"{call} needs the whole profile (the corrections of all its terms), not a selection")
        return self._corrections, self._difference

    def fit(self, model):
        """Fit *model* ("bpp", "cole-davidson") to R1 of the selection (one nucleus and temperature); return a
        `models.Fit` with R1_0_per_s, tau_ps (and beta). Model and weights in `models`."""
        from .models import fit
        return fit(model, self.field_MHz, self.R1_per_s, self.R1_err_per_s, "field_MHz")

    def superpose(self, T_ref):
        """Return the shift factors a_T = tau(T) / tau(T_ref) that lay the profiles of the selection (one nucleus)
        onto the one at *T_ref* in K, and the master curve (`models.superpose`)."""
        from .models import superpose
        return superpose(self.field_MHz, {T: self.sel(temperature=T).R1_per_s for T in self.temperatures_K}, T_ref)

    def correlation_times(self):
        """Return tau in ps and its error of each temperature of the selection (`models.TemperatureSeries`, with
        ``fit("vft")``); the selection must hold one pair of groups and contribution per temperature."""
        from .models import TemperatureSeries
        c, t = self._corrections, self.terms
        keys = ("temperature_K", "pair", "group", "partner", "contribution")
        chosen = set(zip(*(t[k].tolist() for k in keys)))
        rows = np.array([k in chosen for k in zip(*(c[k].tolist() for k in ("T/K", *keys[1:])))])
        T = c["T/K"][rows]
        if len(set(T.tolist())) != len(T):
            held = sorted(set(zip(*(c[k][rows].tolist() for k in ("pair", "contribution", "group", "partner")))))
            raise ValueError("correlation_times: one term per temperature needed; this selection holds "
                             + ", ".join(f"{p} {k} {g}->{q}" for p, k, g, q in held)
                             + ". Select one with sel(pair=..., contribution=..., group=..., partner=...).")
        order = np.argsort(T)
        return TemperatureSeries({"T/K": T[order], "tau/ps": c["tau/ps"][rows][order],
                                  "error/ps": c["error/ps"][rows][order]})

    def save(self, directory):
        """Write the profile to ``<directory>/profile.npz``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "profile.npz", field_MHz=self.field_MHz, R1_per_s=self._R1, R1_err_per_s=self._err,
                 **{f"terms/{k}": v for k, v in self.terms.items()},
                 **{f"groups/{k}": np.asarray(v) for k, v in self.groups_table.items()},
                 **{f"corrections/{k}": v for k, v in self._corrections.items()},
                 **{f"difference/{k}": v for k, v in (self._difference or {}).items()})

    @classmethod
    def load(cls, directory):
        """Read a profile written by `save`."""
        with np.load(Path(directory) / "profile.npz") as f:
            part = {p: {k.split("/", 1)[1]: f[k] for k in f.files if k.startswith(p + "/")}
                    for p in ("terms", "groups", "corrections", "difference")}
            return cls(f["field_MHz"], f["R1_per_s"], f["R1_err_per_s"], part["terms"], part["groups"],
                       part["corrections"], difference=part["difference"] or None)

    def _weights(self):
        """Weight N_covered / N of each term (specs/equivalent-groups.md)."""
        t, g = self.terms, self.groups_table
        T, nuclei = set(t["temperature_K"].tolist()), set(t["nucleus"].tolist())
        if len(T) != 1 or len(nuclei) != 1:
            raise ValueError(f"a rate needs one nucleus and one temperature; this selection holds {', '.join(sorted(nuclei))} "
                             f"at {', '.join(f'{x:g}' for x in sorted(T))} K. Use sel(nucleus=..., temperature=...).")
        nucleus = nuclei.pop()
        spins = dict(zip(g["group"].tolist(), g["spins"]))
        observed = self._observed or [n for n, nu in zip(g["group"].tolist(), g["nucleus"]) if nu == nucleus]
        covered = [g["spins"][(g["nucleus"] == nucleus) & (g["residue"] == r)].sum() if a == "all" else spins[a]
                   for a, r in zip(t["group"].tolist(), t["residue"])]
        return np.array(covered, float) / sum(spins[n] for n in observed)


class Corrections:
    """Parameters of the corrections, one row per pair of groups and temperature."""

    def __init__(self, columns):
        self.columns = columns

    def table(self):
        """Return the corrections as a printable `Table`."""
        return Table(self.columns)


class Table(dict):
    """Columns by name; prints as a text table."""

    def __str__(self):
        cols = {k: [_format(v) for v in np.atleast_1d(vals)] for k, vals in self.items()}
        width = {k: max([len(k), *map(len, v)]) for k, v in cols.items()}
        lines = ["  ".join(k.rjust(width[k]) for k in cols)]
        lines += ["  ".join(cols[k][i].rjust(width[k]) for k in cols) for i in range(len(next(iter(cols.values()))))]
        return "\n".join(lines)

    __repr__ = __str__


def _format(v):
    if isinstance(v, (str, np.str_)):
        return str(v)
    return "-" if np.isnan(v) else f"{v:.4g}"


def _resolved(names, contributions, key):
    """Refuse a split or selection by group where a term holds the sum over the groups ("all")."""
    if (names == "all").any():
        raise GroupError(f"the {', '.join(sorted(set(contributions[names == 'all'].tolist())))} terms are not resolved "
                         f"by {key} (2023 tables hold the weighted sum over the groups). Select contribution=\"intra\", "
                         "or run compute again.")


# ---- runs of one temperature -> one row of results per pair of groups -------------------------------------------

def _analyse(runs, config, T):
    """Check the runs of one temperature and compute J^n of every row of the config pairs; return rows, ref run."""
    if missing := [r for r in config["runs"] if r not in runs]:
        raise ValueError(f"{T:g} K: run {', '.join(missing)} is not in the file (runs: {', '.join(runs)}). "
                         "Select the runs with runs: [...] in the config.")
    runs = sorted((runs[r] for r in config["runs"]), key=lambda c: c.t_s[1])      # finest first
    L = np.array([c.box_m for c in runs])
    spread = L.max(0) / L.min(0) - 1
    if spread.max() > BOX_TOLERANCE:
        k = spread.argmax()
        a, b = runs[L[:, k].argmin()], runs[L[:, k].argmax()]
        raise BoxMismatchError(f"{T:g} K: box of '{a.run}' ({a.box_m[k] * 1e9:.4f} nm) and '{b.run}' "
                               f"({b.box_m[k] * 1e9:.4f} nm) differ by {100 * spread.max():.2f} %. Runs of one "
                               "temperature must have the same box. Select one run with runs: [...].")
    ref = max(runs, key=lambda c: c.run_s)
    k = config["correction"]
    rows = [_row(runs, ref, n, k, T) for n, pair in enumerate(ref.nuclei) if pair in config["pairs"]]
    if not (problems := _check(rows, ref, T)):
        return rows, ref
    master = k["master_curve"] or []
    if T in (k["accept_unconverged"] or []):
        for r in rows:
            if r["converged"] == "no":
                r["converged"] = "accepted"
                r["provenance"] += " | NOT CONVERGED, accepted by correction.accept_unconverged"
    elif T in master:
        raise NotConvergedError("\n".join(problems) + f"\n{T:g} K is in correction.master_curve, which takes converged "
                                f"temperatures only. Remove it there, or set correction.accept_unconverged: [{T:g}].")
    elif not master:
        raise NotConvergedError("\n".join(problems) + f"\nExtend the run, set correction.master_curve: [converged "
                                f"temperatures], or set correction.accept_unconverged: [{T:g}] to use it anyway "
                                "(marked in the result).")
    return rows, ref                                    # rows with converged "no" are transferred by NMRD.run


def _row(runs, ref, n, k, T):
    """Hwang-Freed / KWW + difference of row *n* of *ref* (stitched over the runs); J^n, tau, provenance."""
    key = (ref.observed[n], ref.partner[n], ref.contribution[n], ref.observed_residue[n], ref.partner_residue[n],
           ref.nuclei[n])
    obs, par, con, res_o, res_p, pair = key
    inter = con == "inter"
    model = k["inter"] if inter else k["intra"]
    L = ref.box_m.min()
    G0, d = _distance(ref, n)
    D = D_model = t_tr = np.nan
    if inter:
        D = sum(_diffusion(ref, r, T) for r in (res_o, res_p))
        D_model = D
        if k["diffusion"] == "yeh-hummer":                             # P eq. 31, in the model part only
            D_model += 2 * KB * T * YEH_HUMMER_XI / (6 * np.pi * _viscosity(k, T) * 1e-3 * L)
    boxed = inter and model == "hwang-freed" and ref.estimator == "minimum-image"
    if boxed:
        t_tr = hwang_freed.trusted_time_s(L, D)

    t_parts, x_parts, used, limit = [], [], [], 0.0
    for c in runs:
        m = [i for i, x in enumerate(zip(c.observed, c.partner, c.contribution, c.observed_residue,
                                         c.partner_residue, c.nuclei)) if x == key]
        if not m:
            raise ValueError(f"{T:g} K: run '{c.run}' has no row {pair} {con} {obs}->{par}")
        end = min(c.run_s / 4, hwang_freed.trusted_time_s(c.box_m.min(), D) if boxed else np.inf)
        if t_parts and end <= limit:                                   # a finer run covers this window already
            continue
        if t_parts and c.t_s[1] > limit:
            raise RunGapError(f"{pair} {con} at {T:g} K: no data between {limit * 1e12:.4g} ps (end of "
                              f"'{used[-1].split()[0]}') and {c.t_s[1] * 1e12:.4g} ps (start of '{c.run}').")
        take = (c.t_s > limit if t_parts else c.t_s >= 0) & (c.t_s <= end)
        if not take.any():
            continue
        x = c.g_m6[m[0]][:, take] / G0
        if boxed:                                                      # P eq. 32
            x = x * _tabulated(lambda u: hwang_freed.box_factor(u, c.box_m.min() / (2 * d)), D * c.t_s[take] / d**2)
        t_parts.append(c.t_s[take])
        x_parts.append(x)
        used.append(f"{c.run} {limit * 1e12:.4g} to {c.t_s[take][-1] * 1e12:.4g} ps (box {c.box_m.min() * 1e9:.4f} nm)")
        limit = max(limit, end)
    t = np.concatenate(t_parts)
    blocks = max(len(x) for x in x_parts)
    x = np.concatenate([np.pad(p, ((0, blocks - len(p)), (0, 0)), constant_values=np.nan) for p in x_parts], 1)
    x = x[np.isfinite(x).all(1)]
    if not len(x):
        raise ValueError(f"{pair} {con} at {T:g} K: no block covers the whole window")
    mean = x.mean(0)

    A = tau_K = beta = np.nan
    if model == "hwang-freed":
        lam = ref.r_max_m[n] / d if ref.estimator == "followed" else None
        g_model = _tabulated(lambda u: hwang_freed.correlation(u, lam), D * t / d**2)
        J_model = _hwang_freed_J(d, D_model)
        tau_model = 4 / 9 * d**2 / D_model                                                         # P eq. 23
        detail = f"d {d * 1e9:.4f} nm, D' {D:.4g} m2/s" + (f", D' model {D_model:.4g} m2/s (Yeh-Hummer)"
                                                           if D_model != D else "")
    elif model == "kww":
        A, tau_K, beta = _kww_fit(t, mean, k["kww_fit_ps"], pair, T)
        g_model = kww(t, A, tau_K, beta)
        def J_model(w): return kww_spectral_density(w, A, tau_K, beta)
        tau_model = kww_correlation_time_s(A, tau_K, beta)
        detail = f"A {A:.4g}, tau_K {tau_K * 1e12:.4g} ps, beta {beta:.4g}, fit {k['kww_fit_ps'][pair]} ps"
        keep = t <= k["kww_fit_ps"][pair][1] * 1e-12        # beyond the fit window the KWW model carries G (P eq. 45)
        t, x, g_model = t[keep], x[:, keep], g_model[keep]
    else:
        g_model, tau_model, detail = 0.0, 0.0, "plain transform"
        def J_model(w): return np.zeros(np.shape(w))
    cut = (f", R = {ref.r_max_m[n] * 1e9:.3g} nm" if ref.estimator == "followed" and inter else "")
    return _difference(dict(
        temperature_K=float(T), pair=pair, nucleus=pair.split("-")[0], partner_nucleus=pair.split("-")[1],
        group=obs, partner=par, contribution=con, residue=res_o, partner_residue=res_p, model=model,
        G0=G0, d=d, D=D, D_model=D_model, t_tr=t_tr, J_model=J_model, tau_model=tau_model,
        run_over=ref.run_s * D / d**2 if inter else np.nan, A=A, tau_K=tau_K, beta=beta, converged="-",
        provenance=f"{pair} {con} {obs}->{par} | {T:g} K | runs {'; '.join(used)} | estimator {ref.estimator}{cut} | "
                   f"G(0) {G0:.4g} m^-6 from lag 0" + (" + uniform liquid beyond R" if inter else "") +
                   f" | model {model}: {detail} | t_max {t[-1] * 1e9:.4g} ns | md2nmrdp {__version__}"), t, x - g_model)


def _difference(r, t, dg, spread=None):
    """Set the difference function of row *r* (t in s, dg[block, time]) and its integrals Delta tau (P eq. 34) and
    tau in s; *spread* [curve, time] (transferred rows) adds the standard deviation of tau over its curves to the
    block error."""
    mean = dg.mean(0)
    cum = np.r_[0, np.cumsum(np.diff(t) * (mean[1:] + mean[:-1]) / 2)]                 # Delta tau(t)
    err = np.trapezoid(dg, t, axis=1).std(ddof=1) / np.sqrt(len(dg)) if len(dg) > 1 else np.nan
    if spread is not None:
        err = np.hypot(np.nan_to_num(err), np.trapezoid(spread, t, axis=1).std(ddof=1))
    r.update(t=t, dg=dg, spread=spread, dtau=cum[-1], dtau_half=np.interp(t[-1] / 2, t, cum),
             tau=r["tau_model"] + cum[-1], tau_err=err)
    return r


def _hwang_freed_J(d, D_model):
    """J^n_HF(omega) in s of distance *d* in m and D' in m^2/s (Paschek 2024 eq. 21)."""
    return lambda w: d**2 / D_model * hwang_freed.spectral_density(w * d**2 / D_model)


# ---- master curve of the difference function in reduced time (specs/hwang-freed-correction.md, item 8) ---------

def _transferable(r):
    return r["contribution"] == "inter" and r["model"] == "hwang-freed"


def _key(r):
    return tuple(r[k] for k in KEY)


def _reduced(r):
    """Mean difference function of inter row *r* on the reduced time `U` (u = D't/d^2); nan beyond its data."""
    return np.interp(U, r["D"] * r["t"] / r["d"]**2, r["dg"].mean(0), right=np.nan)


def _master(keys, temperatures_K, dg_u, master_K):
    """Difference functions of the *master_K* temperatures on `U`, per pair of groups: key -> [temperature, u].
    Beyond its data a curve is 0 (the master temperatures have reached the plateau of the integral)."""
    out = {}
    for key, T, g in zip(keys, temperatures_K, dg_u):
        if T in master_K and np.isfinite(g[0]):
            out.setdefault(key, []).append(np.nan_to_num(g))
    return {k: np.array(v) for k, v in out.items()}


def _transfer(r, curves, master_K):
    """Continue the difference function of inter row *r* beyond its own data with the master *curves* in reduced
    time (finding A2); a row without data (*r* has no "t") takes the master curve alone.

    The mean of the curves continues each block; the error adds the standard deviation over the curves, each master
    temperature used alone, to the block error (`_difference`, `_rate`)."""
    d2D = r["d"]**2 / r["D"]
    end = r["t"][-1] / d2D if "t" in r else -1.0
    own = U <= end
    blocks = (np.array([np.where(own, np.interp(U, r["t"] / d2D, g), curves.mean(0)) for g in r["dg"]])
              if "t" in r else curves.mean(0)[None])
    _difference(r, U * d2D, blocks, np.where(own, blocks.mean(0), curves))
    r["dg_u"], r["converged"] = r["dg"].mean(0), "transferred"
    r["provenance"] = r.get("provenance", "") + (
        f" | TRANSFERRED: difference function beyond u = D't/d^2 = {max(end, 0):.3g} from the master curve of "
        f"{', '.join(f'{T:g}' for T in master_K)} K; error includes the spread over these temperatures")


def _check(rows, ref, T):
    """Plateau of the difference integral and run length, on the sum over the groups of each nucleus pair; mark
    each inter row converged "yes" or "no" and return the problems."""
    keys = {}
    for r in rows:
        if r["contribution"] == "inter" and r["model"] == "hwang-freed":
            keys.setdefault((r["pair"], r["residue"], r["partner_residue"]), []).append(r)
    problems = []
    for (pair, a, b), rs in keys.items():
        w = np.array([_spins(ref, r) * r["G0"] for r in rs])
        change = abs(w @ [r["dtau"] - r["dtau_half"] for r in rs]) / abs(w @ [r["tau"] for r in rs])
        run_over = min(r["run_over"] for r in rs)
        bad = []
        if run_over < MIN_RUN:
            bad.append(f"the run covers {run_over:.0f} times d2/D' (needed: {MIN_RUN}, target: {TARGET_RUN[0]})")
        if change > PLATEAU_TOLERANCE:
            bad.append(f"the integral of the difference function changes by {100 * change:.1f} % of tau between "
                       "t_max/2 and t_max")
        for r in rs:
            r["converged"] = "no" if bad else "yes"
        if bad:
            problems.append(f"{pair} inter ({a}-{b}) at {T:g} K: " + "; ".join(bad) + ".")
    return problems


def _rate(r, frequency_MHz):
    """R1 in s^-1 of one row on the Larmor frequencies of its observed nucleus, and its block error."""
    field_T = 2 * np.pi * frequency_MHz * 1e6 / GAMMA_RAD_S_T[r["nucleus"]]

    def rate(dg):
        return relaxation_rate(lambda w: r["G0"] * (r["J_model"](w) + cosine_transform(r["t"], dg, w)),
                               r["nucleus"], r["partner_nucleus"], field_T)
    R1 = rate(r["dg"].mean(0))
    err = (np.std([rate(g) for g in r["dg"]], 0, ddof=1) / np.sqrt(len(r["dg"])) if len(r["dg"]) > 1
           else np.full_like(R1, np.nan))
    if r.get("spread") is not None:                                   # transferred: spread over the master curves
        err = np.hypot(np.nan_to_num(err), np.std([rate(g) for g in r["spread"]], 0, ddof=1))
    return R1, err


def _corrections(rows):
    """Columns of the corrections table."""
    col = {"T/K": "temperature_K", "pair": "pair", "group": "group", "partner": "partner",
           "contribution": "contribution", "model": "model", "converged": "converged"}
    out = {name: np.array([r[k] for r in rows]) for name, k in col.items()}
    num = {"G0/nm-6": ("G0", 1e-54), "d/nm": ("d", 1e9), "D'/1e-11 m2/s": ("D", 1e11), "D'model/1e-11 m2/s": ("D_model", 1e11),
           "t_tr/ns": ("t_tr", 1e9), "tau_model/ps": ("tau_model", 1e12), "dtau/ps": ("dtau", 1e12),
           "tau/ps": ("tau", 1e12), "error/ps": ("tau_err", 1e12), "run/(d2/D')": ("run_over", 1),
           "A": ("A", 1), "tau_K/ps": ("tau_K", 1e12), "beta": ("beta", 1)}
    out |= {name: np.array([r[k] * s for r in rows], float) for name, (k, s) in num.items()}
    out["t_max/ns"] = np.array([r["t"][-1] * 1e9 for r in rows])
    out["f_ecc"] = np.array([r["tau_model"] / r["tau"] if r["contribution"] == "inter" and r["model"] == "hwang-freed"
                             else np.nan for r in rows])
    return out


def _spins(ref, r):
    """Number of observed spins a row covers (all groups of the nucleus in the residue for "all")."""
    if r["group"] != "all":
        return ref.group_spins[list(ref.groups).index(r["group"])]
    return ref.group_spins[(ref.group_nucleus == r["nucleus"]) & (ref.group_residue == r["residue"])].sum()


def _distance(c, n):
    """Structural G(0) in m^-6 of row *n* of run *c* and, for inter rows, the distance of closest approach d in m."""
    G0 = np.nanmean(c.g0_m6[n])
    if c.contribution[n] != "inter":
        return G0, np.nan
    rho = c.partner_density_m3[n]
    if c.estimator == "minimum-image":
        G0 += 4 * np.pi * rho / (3 * (c.box_m.min() / 2) ** 3)       # uniform liquid beyond R = L/2
    return G0, (4 * np.pi * rho / (3 * G0)) ** (1 / 3)                 # P eqs. 10-13


def _diffusion(c, residue, T):
    D = np.nanmean(c.diffusion_m2_s[list(c.residues).index(residue)])
    if not np.isfinite(D):
        raise ValueError(f"{T:g} K: no self-diffusion coefficient of {residue} in run '{c.run}'")
    return D


def _viscosity(k, T):
    eta = {float(t): v for t, v in k["viscosity_mPas"].items()}
    if float(T) not in eta:
        raise ValueError(f"correction.viscosity_mPas: no value at {T:g} K (given: {', '.join(map(str, eta))})")
    return eta[float(T)]


def _kww_fit(t_s, g, windows, pair, T):
    """Fit A exp(-(t/tau)^beta) to g inside the window of *pair* (ps); return A, tau in s, beta (P eq. 35)."""
    if not windows or pair not in windows:
        raise ValueError(f"correction.kww_fit_ps: no fit window for {pair} (e.g. {pair}: [200, 2000]); "
                         "or set correction.intra: none")
    lo, hi = windows[pair]
    w = (t_s >= lo * 1e-12) & (t_s <= hi * 1e-12)
    if w.sum() < 4:
        raise ValueError(f"{pair} intra at {T:g} K: fewer than 4 points in correction.kww_fit_ps {windows[pair]}")
    p, _ = curve_fit(kww, t_s[w] * 1e12, g[w], p0=(1.0, np.sqrt(lo * hi), 0.5),
                     bounds=([0, 1e-6, 0.05], [2, np.inf, 1]))
    return p[0], p[1] * 1e-12, p[2]


def _tabulated(f, u):
    """Evaluate f on 50 log-spaced points per decade of the positive u and interpolate in log u; f(0) at u = 0."""
    u = np.asarray(u, float)
    out = np.full(u.shape, float(np.ravel(f(np.zeros(1)))[0]))
    pos = u > 0
    if pos.any():
        lo, hi = u[pos].min(), u[pos].max()
        grid = np.geomspace(lo, hi, max(2, int(50 * np.log10(hi / lo)) + 2))
        out[pos] = np.interp(np.log(u[pos]), np.log(grid), f(grid))
    return out


# ---- trajectory stage of one run ----------------------------------------------------------------------------------

def _trajectory_stage(u, groups, molecules, config, run, T):
    """G(t) of every pair of groups, MSD of the residues, as `Correlations` of one run."""
    from . import trajectory

    resname = config["residues"]
    selection = " or ".join(f"(resname {resname[r]} and name {' '.join(names)})" for r, _, names in groups.values())
    sel = u.select_atoms(selection)
    index = {g: np.flatnonzero((sel.resnames == resname[r]) & np.isin(sel.names, names))
             for g, (r, _, names) in groups.items()}
    with tempfile.TemporaryDirectory(dir=os.getcwd()) as tmp:
        path = Path(tmp) / "positions.npy"
        trajectory.extract(u, selection, path)
        meta = dict(np.load(path.with_suffix(".npz")))
        n = len(np.load(path, mmap_mode="r"))
        lags = np.unique(np.r_[0, np.geomspace(1, max(n // 4, 1), int(20 * np.log10(max(n / 4, 1))) + 2).astype(int)])
        fit_s = tuple(np.asarray(config["correction"]["msd_fit_ns"], float) * 1e-9)
        t_s = lags * float(meta["dt_ps"]) * 1e-12
        if ((t_s >= fit_s[0]) & (t_s <= fit_s[1])).sum() < 2:          # before the correlator, not hours later
            raise ValueError(f"run {run} at {T:g} K: no two MSD lags inside msd_fit_ns = {fit_s[0] * 1e9:g} to "
                             f"{fit_s[1] * 1e9:g} ns (lags {t_s[0]:.3g} to {t_s[-1]:.3g} s); set correction.msd_fit_ns "
                             f"inside the first quarter of the run")
        origins = np.unique(np.linspace(0, n - 1 - lags[-1], min(1000, n - lags[-1])).astype(int))   # all reach every lag
        r_max = min(CUTOFF_A, meta["box_A"].min() / 2)
        volume = np.prod(meta["box_A"])
        todo, reverse = [], []
        for pair in config["pairs"]:
            I, S = pair.split("-")
            for a, (ra, na, _) in groups.items():
                for b, (rb, nb, _) in groups.items():
                    for con in ("intra", "inter"):
                        key = (a, b, con)
                        if (na, nb) != (I, S) or key in todo or key in reverse or (con == "intra" and ra != rb):
                            continue
                        (reverse if (b, a, con) in todo else todo).append(key)
        jobs = {k: (index[k[0]], index[k[1]], r_max if k[2] == "inter" else None) for k in todo}
        rows = {k: r for k, r in _correlate(path, jobs, lags, origins).items()
                if np.nansum(r["g_A6"][..., 0])}                             # no pair (one spin, intra): no row
        for a, b, con in reverse:
            if (b, a, con) in rows:                                          # G^ab = G^ba N_b / N_a (symmetric pair sum)
                r = rows[(b, a, con)]
                rows[(a, b, con)] = dict(r, g_A6=r["g_A6"] * len(index[b]) / len(index[a]), n_observed=len(index[a]),
                                         partner_density_A3=len(index[b]) / volume)
        com_resnames = u.residues[np.unique(sel.resindices)].resnames
        msd = {key: trajectory.msd(meta["com_A"][:, com_resnames == resname[key]], lags, origins) for key in molecules}
    return from_trajectory(rows, msd, meta, groups, molecules, run=run, temperature_K=T, msd_fit_s=fit_s)


_X = {}   # positions and metadata of one worker


def _open(path):
    _X["x"] = np.load(path, mmap_mode="r")
    meta = np.load(Path(path).with_suffix(".npz"))
    _X["box"], _X["residue"] = meta["box_A"], meta["residue"]


def _block(task):
    """One block of origins: `trajectory.dipolar_correlation` on it, its sub-blocks averaged back to one block."""
    from . import trajectory

    key, b, i, j, lags, origins, r_max = task
    r = trajectory.dipolar_correlation(_X["x"], _X["box"], i, j, lags, origins, r_max, same_molecule=_X["residue"])
    n = np.array([(s[:, None] + lags < len(_X["x"])).sum(0) for s in trajectory._blocks(origins)])   # [sub-block, lag]
    with np.errstate(invalid="ignore"):
        r["g_A6"] = (np.nan_to_num(r["g_A6"]) * n).sum(1) / n.sum(0)
    return key, b, r


def _correlate(path, jobs, lags, origins):
    """Run `trajectory.dipolar_correlation` of every job (key -> i, j, r_max_A) on the positions file *path*, the
    blocks of origins in parallel on the CPUs of the job; the result equals the serial calls."""
    from multiprocessing import get_context

    from . import trajectory

    blocks = trajectory._blocks(origins)
    workers = min(len(os.sched_getaffinity(0)), len(jobs) * len(blocks))
    if workers < 2 or min(map(len, blocks)) < trajectory.N_BLOCKS:   # one CPU, or blocks too small to split
        _open(path)
        out = {k: trajectory.dipolar_correlation(_X["x"], _X["box"], i, j, lags, origins, r_max,
                                                 same_molecule=_X["residue"]) for k, (i, j, r_max) in jobs.items()}
        _X.clear()
        return out
    tasks = [(k, b, i, j, lags, block, r_max) for k, (i, j, r_max) in jobs.items() for b, block in enumerate(blocks)]
    out = {}
    with get_context("forkserver").Pool(workers, _open, (str(path),)) as pool:
        for k, b, r in pool.imap_unordered(_block, tasks):
            out.setdefault(k, dict(r, g_A6=np.empty((len(r["g_A6"]), len(blocks), len(lags)))))["g_A6"][:, b] = r["g_A6"]
    return out


def _universe(folders, trajectory_folder=None):
    """MDAnalysis universe of the first topology found in *folders*; with *trajectory_folder*, of the first topology
    (in the order of TOPOLOGIES) with as many atoms as the trajectory found there."""
    import MDAnalysis as mda

    if trajectory_folder is None:
        return mda.Universe(str(_find(folders, TOPOLOGIES, "topology")[0]))
    traj = list(map(str, _find([trajectory_folder], TRAJECTORIES, "trajectory", one=False)))
    tops = [p for folder in folders for ext in TOPOLOGIES for pattern in (f"*.{ext}", f"*/*.{ext}")
            for p in sorted(Path(folder).glob(pattern))]
    for top in tops:
        try:
            return mda.Universe(str(top), *traj)
        except ValueError:                                  # atom counts of topology and trajectory differ
            continue
    raise FileNotFoundError(f"no topology ({', '.join(TOPOLOGIES)}) in {', '.join(map(str, folders))} or one folder "
                            f"below with as many atoms as {traj[0]}" + (f"; tried {', '.join(map(str, tops))}" if tops else ""))


def _find(folders, extensions, what, one=True):
    """Files of the first extension found in a folder of *folders* or one folder below; natural order."""
    for folder in folders:
        for ext in extensions:
            for pattern in (f"*.{ext}", f"*/*.{ext}"):
                files = sorted(Path(folder).glob(pattern),
                               key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", str(p))])
                if one and len(files) > 1:
                    raise ValueError(f"several {what} files: {', '.join(map(str, files))}; keep one")
                if files:
                    return files
    raise FileNotFoundError(f"no {what} file ({', '.join(extensions)}) in {', '.join(map(str, folders))} "
                            "or one folder below")
