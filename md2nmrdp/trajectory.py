"""Trajectory stage: unwrapped positions, dipolar correlation functions and MSD.

Estimator ``followed`` of ``specs/trajectory-stage.md``: at each time origin the pairs inside the cut-off are
found with the minimum image, then each pair is followed with the unwrapped displacements of its two atoms,
without a new image during the lag. Written from the equations (Paschek 2024, J. Chem. Phys. 160, 074102,
eqs. 4-5); no MDorado code.

Units are those of the MD output: positions in Å, lags and origins in frames. The writer of the file of one
temperature converts to SI.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

N_BLOCKS = 10                # origins are grouped in this many blocks along the trajectory for the errors
MAX_PAIRS = 5_000_000        # pairs held in memory at once


def extract(universe, selection, path):
    """Write the unwrapped positions of the atoms in *selection* to *path* and their metadata next to it.

    *path* (``.npy``) gets a ``float32`` array ``[frame, atom, 3]`` in Å, to be opened with ``mmap_mode="r"``.
    ``path.with_suffix(".npz")`` gets ``box_A`` (3,), ``dt_ps``, ``names`` and ``residue`` (residue number of
    each selected atom, from 0) and ``com_A[frame, residue, 3]``, the centre of mass of each residue.
    Molecules are made whole in the first frame; afterwards each atom is unwrapped with
    ``x_t = x_t - L rint((x_t - x_{t-1}) / L)``, valid while no atom moves more than L/2 between frames.

    Parameters
    ----------
    universe : MDAnalysis.Universe
        Trajectory with a constant orthorhombic box and atom masses.
    selection : str
        MDAnalysis selection of the spins.
    path : str or Path
        Output ``.npy`` file.

    Raises
    ------
    ValueError
        No box, a box that is not orthorhombic, or a box that changes during the run (NPT).
    """
    sel = universe.select_atoms(selection)
    whole = sel.residues.atoms
    resindices, first, res = np.unique(whole.resindices, return_index=True, return_inverse=True)
    in_sel = np.searchsorted(whole.indices, sel.indices)
    masses = whole.masses
    mass_res = np.bincount(res, masses)
    traj = universe.trajectory
    out = np.lib.format.open_memmap(path, "w+", np.float32, (len(traj), len(sel), 3))
    com = np.empty((len(traj), len(resindices), 3), np.float32)
    for f, ts in enumerate(traj):
        box = ts.dimensions
        if box is None or not np.allclose(box[3:], 90):
            raise ValueError(f"frame {f}: needs a cubic or orthorhombic box, got {box}")
        raw = whole.positions.astype(np.float64)
        if f == 0:
            L = box[:3].astype(np.float64)
            x = raw - L * np.rint((raw - raw[first][res]) / L)
        elif not np.allclose(box[:3], L, rtol=1e-6, atol=0):
            raise ValueError(f"frame {f}: box {box[:3]} differs from {L} (NPT?); needs one constant box")
        else:
            x = raw - L * np.rint((raw - x) / L)
        out[f] = x[in_sel]
        com[f] = np.stack([np.bincount(res, masses * x[:, k]) for k in range(3)], 1) / mass_res[:, None]
    out.flush()
    np.savez(Path(path).with_suffix(".npz"), box_A=L, dt_ps=traj.dt, names=sel.names.astype(str),
             residue=res[in_sel], com_A=com)


def dipolar_correlation(positions_A, box_A, i, j, lags, origins, r_max_A, r_min_A=0.0, same_molecule=None):
    """Compute G(t) = (1/N_i) < sum_i sum_j P2(cos theta_ij(t)) / (r_ij(0)^3 r_ij(t)^3) > of followed pairs.

    At each origin the pairs with ``r_min_A <= r_ij(0) < r_max_A`` are taken with the minimum image; after a
    lag, ``r_ij(t) = r_ij(0) + dx_j(t) - dx_i(t)`` with the unwrapped displacements (estimator ``followed``,
    ``specs/trajectory-stage.md``). The summand is ``(1.5 c^2 - 0.5 r0^2 rt^2) / (r0^5 rt^5)``, ``c = r0 . rt``
    (Paschek 2024, eqs. 4-5). If *i* and *j* are the same atoms, each pair is found once and counted for both
    spins.

    Parameters
    ----------
    positions_A : array [frame, atom, 3]
        Unwrapped positions in Å (the ``.npy`` of `extract`, memory-mapped is fine).
    box_A : array
        Box lengths in Å (the first three values are used).
    i, j : array of int
        Atom indices of the observed and the partner spins.
    lags, origins : array of int
        Lags and time origins in frames. A lag that runs past the last frame is skipped for that origin.
    r_max_A : float, sequence of float or None
        Cut-off in Å, at most L/2. A sequence gives the outer edges of shells, the last one is the cut-off.
        None: intramolecular pairs (same residue in *same_molecule*), no cut-off.
    r_min_A : float
        Inner edge of the first shell in Å.
    same_molecule : array of int, optional
        Residue index of each atom. With a cut-off, pairs within one residue are left out (intermolecular).

    Returns
    -------
    dict
        ``lags`` (frames), ``g_A6[shell, block, lag]`` in Å^-6 (mean of each block of origins; nan where a block
        has no origin for that lag), ``r_edges_A``, ``n_observed``, ``partner_density_A3`` (partner spins per Å^3).
    """
    L = np.asarray(box_A, np.float64)[:3]
    i, j, lags = np.asarray(i), np.asarray(j), np.asarray(lags)
    like = np.array_equal(i, j)
    if r_max_A is None:
        if same_molecule is None:
            raise ValueError("intramolecular pairs (r_max_A=None) need same_molecule")
        edges, per_atom = np.array([0.0, np.inf]), len(j)
    else:
        edges = np.r_[r_min_A, np.atleast_1d(r_max_A)].astype(np.float64)
        if np.any(np.diff(edges) <= 0) or edges[-1] > L.min() / 2:
            raise ValueError(f"shell edges {edges} must increase, and r_max_A must not exceed L/2 = {L.min() / 2}")
        per_atom = len(j) / L.prod() * 4 / 3 * np.pi * edges[-1] ** 3
    chunk = max(1, int(MAX_PAIRS / max(per_atom, 1)))
    g = np.zeros((len(edges) - 1, N_BLOCKS, len(lags)))
    n = np.zeros((N_BLOCKS, len(lags)))
    for b, block in enumerate(_blocks(origins)):
        for o in block:
            ok = np.flatnonzero(o + lags < len(positions_A))
            n[b, ok] += 1
            x0 = np.asarray(positions_A[o])
            dx = np.asarray(positions_A[o + lags[ok]]) - x0
            for s in range(0, len(i), chunk):
                a, c, r0, shell = _pairs(x0, L, i[s:s + chunk], j, edges, same_molecule, like)
                r02 = (r0 * r0).sum(1)
                w0 = r02 ** -2.5
                for k, d in zip(ok, dx):
                    rt = r0 + d[c] - d[a]
                    rt2 = (rt * rt).sum(1)
                    cos = (r0 * rt).sum(1)
                    g[:, b, k] += np.bincount(shell, (1.5 * cos * cos - 0.5 * r02 * rt2) * w0 * rt2 ** -2.5,
                                              len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g *= (2.0 if like else 1.0) / len(i) / n
    return {"lags": lags, "g_A6": g, "r_edges_A": edges, "n_observed": len(i),
            "partner_density_A3": len(j) / L.prod()}


def msd(positions_A, lags, origins):
    """Compute the mean square displacement of unwrapped particles, per block of time origins.

    Parameters
    ----------
    positions_A : array [frame, particle, 3]
        Unwrapped positions in Å, usually the centres of mass ``com_A`` written by `extract`.
    lags, origins : array of int
        Lags and time origins in frames.

    Returns
    -------
    dict
        ``lags`` (frames) and ``msd_A2[block, lag]`` in Å^2 (nan where a block has no origin for that lag).
    """
    lags = np.asarray(lags)
    out, n = np.zeros((N_BLOCKS, len(lags))), np.zeros((N_BLOCKS, len(lags)))
    for b, block in enumerate(_blocks(origins)):
        for o in block:
            ok = np.flatnonzero(o + lags < len(positions_A))
            d = np.asarray(positions_A[o + lags[ok]], np.float64) - positions_A[o]
            out[b, ok] += (d * d).sum(2).mean(1)
            n[b, ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"lags": lags, "msd_A2": out / n}


def _blocks(origins):
    """Split the sorted time origins into N_BLOCKS contiguous blocks."""
    origins = np.sort(np.asarray(origins))
    if len(origins) < N_BLOCKS:
        raise ValueError(f"needs at least {N_BLOCKS} time origins, got {len(origins)}")
    return np.array_split(origins, N_BLOCKS)


def _pairs(x0, L, i, j, edges, same_molecule, like):
    """Find the pairs (i, j) of one origin inside the shells; return atoms a, b, vector r0 (Å) and shell index."""
    if np.isinf(edges[-1]):
        a, b = np.nonzero(same_molecule[i][:, None] == same_molecule[j][None, :])
    else:
        x = np.mod(x0, L)
        x[x >= L] = 0.0                                                  # rounding of np.mod
        pairs = cKDTree(x[i], boxsize=L).sparse_distance_matrix(cKDTree(x[j], boxsize=L), edges[-1],
                                                                output_type="ndarray")
        a, b = pairs["i"], pairs["j"]
    a, b = i[a], j[b]
    keep = a < b if like else a != b
    if same_molecule is not None and not np.isinf(edges[-1]):
        keep &= same_molecule[a] != same_molecule[b]
    a, b = a[keep], b[keep]
    r0 = (x0[b] - x0[a]).astype(np.float32)
    r0 -= (L * np.rint(r0 / L)).astype(np.float32)
    shell = np.searchsorted(edges, np.sqrt((r0.astype(np.float64) ** 2).sum(1)), side="right") - 1
    keep = (shell >= 0) & (shell < len(edges) - 1)
    return a[keep], b[keep], r0[keep], shell[keep]
