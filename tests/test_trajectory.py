"""Trajectory stage on synthetic positions with closed-form references (PLAN.md WP2, specs/trajectory-stage.md)."""
import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.memory import MemoryReader
from scipy.special import spherical_jn

from md2nmrdp.trajectory import N_BLOCKS, _pairs, dipolar_correlation, extract, msd


def mean_and_error(blocks):
    """Mean and standard error over the block axis (second last)."""
    return blocks.mean(-2), blocks.std(-2, ddof=1) / np.sqrt(blocks.shape[-2])


def independent_walkers(rng, n_origins, n_atoms, L, lag_times, D):
    """Segments of free walkers, each from a new uniform start; frame k of a segment is at time lag_times[k]."""
    t = np.r_[0.0, lag_times]
    steps = rng.normal(0, 1, (n_origins, len(t), n_atoms, 3)) * np.sqrt(2 * D * np.diff(t, prepend=0))[:, None, None]
    x = rng.random((n_origins, 1, n_atoms, 3)) * L + np.cumsum(steps, 1)
    return x.reshape(-1, n_atoms, 3), np.arange(n_origins) * len(t)


def test_pair_search_with_image_choice_equals_brute_force():
    rng = np.random.default_rng(1)
    L = np.array([10.0, 11.0, 12.0])
    x = rng.random((200, 3)) * L + rng.integers(-3, 3, (200, 3)) * L       # unwrapped: images of the box
    res = rng.integers(0, 60, 200)
    edges = np.array([1.0, 3.0, 4.5])
    for i, j in [(np.arange(200), np.arange(200)), (np.arange(0, 200, 2), np.arange(1, 200, 2))]:
        like = np.array_equal(i, j)
        a, b, r0, shell = _pairs(x, L, i, j, edges, res, like)
        d = x[j][None] - x[i][:, None]
        d -= L * np.rint(d / L)
        r = np.linalg.norm(d, axis=2)
        ok = (r >= edges[0]) & (r < edges[-1]) & (res[i][:, None] != res[j][None])
        if like:
            ok &= i[:, None] < j[None]
        p, q = np.nonzero(ok)
        found = np.lexsort((b, a))
        assert np.array_equal(a[found], i[p]) and np.array_equal(b[found], j[q])
        np.testing.assert_allclose(r0[found], d[p, q], atol=1e-5)
        np.testing.assert_array_equal(shell[found], np.searchsorted(edges, r[p, q], side="right") - 1)


def test_extract_unwraps_and_msd_is_6Dt(tmp_path):
    rng = np.random.default_rng(2)
    n_mol, n_frames, L, D, dt = 400, 300, 15.0, 0.1, 1.0                   # Å, Å^2/ps, ps
    com = rng.random((1, n_mol, 3)) * L + np.cumsum(rng.normal(0, np.sqrt(2 * D * dt), (n_frames, n_mol, 3)), 0)
    bond = rng.normal(0, 1, (n_mol, 3))
    bond *= 1.5 / np.linalg.norm(bond, axis=1, keepdims=True)
    x = np.stack([com - 0.75 * bond, com + 0.25 * bond], 2).reshape(n_frames, 2 * n_mol, 3)   # masses 1 and 3
    u = mda.Universe.empty(2 * n_mol, n_mol, atom_resindex=np.repeat(np.arange(n_mol), 2), trajectory=True)
    u.add_TopologyAttr("names", ["A", "B"] * n_mol)
    u.add_TopologyAttr("masses", [1.0, 3.0] * n_mol)
    u.load_new((x % L).astype(np.float32), format=MemoryReader, dimensions=[L, L, L, 90, 90, 90], dt=dt)
    extract(u, "name A", tmp_path / "pos.npy")
    pos = np.load(tmp_path / "pos.npy", mmap_mode="r")
    meta = np.load(tmp_path / "pos.npz")
    np.testing.assert_allclose(pos - pos[0], x[:, ::2] - x[0, ::2], atol=2e-3)
    np.testing.assert_allclose(meta["com_A"] - meta["com_A"][0], com - com[0], atol=2e-3)
    np.testing.assert_allclose(meta["com_A"] - pos, 0.75 * bond[None] * np.ones((n_frames, 1, 1)), atol=1e-3)
    assert list(meta["names"][:2]) == ["A", "A"] and list(meta["residue"][:3]) == [0, 1, 2]
    lags = np.array([1, 3, 10, 30, 60])
    m, err = mean_and_error(msd(meta["com_A"], lags, np.arange(0, n_frames - 60, 4))["msd_A2"])
    assert np.all(np.abs(m - 6 * D * lags * dt) < 3 * err), (m, 6 * D * lags * dt, err)

    box = np.tile([L, L, L, 90.0, 90.0, 90.0], (n_frames, 1))
    box[5:, 2] *= 1.02
    u.load_new((x % L).astype(np.float32), format=MemoryReader, dimensions=box, dt=dt)
    with pytest.raises(ValueError, match="constant box"):
        extract(u, "name A", tmp_path / "npt.npy")


def test_ideal_gas_lag_zero_in_shells():
    rng = np.random.default_rng(3)
    n, L, edges = 1000, 16.0, np.array([1.0, 2.0, 3.0, 4.0])
    x = rng.random((100, n, 3)) * L                                      # independent configurations
    atoms = np.arange(n)
    res = dipolar_correlation(x, [L] * 3, atoms, atoms, [0], np.arange(100), edges[1:], r_min_A=edges[0])
    one = dipolar_correlation(x, [L] * 3, atoms, atoms, [0], np.arange(100), 4.0, r_min_A=1.0)
    np.testing.assert_allclose(res["g_A6"].sum(0), one["g_A6"][0])
    m, err = mean_and_error(res["g_A6"][:, :, 0].T)
    rho = (n - 1) / L**3
    expected = 4 * np.pi * rho / 3 * (edges[:-1] ** -3 - edges[1:] ** -3)
    assert np.all(np.abs(m - expected) < 3 * err), (m, expected, err)


def test_rigid_rotation_gives_p2():
    L, r, omega = 20.0, 1.5, 0.1                                        # Å, Å, rad per frame
    t = np.arange(60)
    x = np.zeros((60, 2, 3)) + L / 2
    x[:, 1] += r * np.stack([np.cos(omega * t), np.sin(omega * t), 0 * t], 1)
    lags = np.arange(0, 21)
    expected = r**-6 * 0.5 * (3 * np.cos(omega * lags) ** 2 - 1)
    for i, j, kw in [([0, 1], [0, 1], {}), ([0], [1], {}), ([0, 1], [0, 1], {"r_max_A": None})]:
        g = dipolar_correlation(x, [L] * 3, i, j, lags, np.arange(20), **{"r_max_A": 5.0, **kw},
                                same_molecule=np.array([0, 0]) if kw else None)["g_A6"]
        np.testing.assert_allclose(g[0], np.broadcast_to(expected, g[0].shape), rtol=1e-5, atol=1e-9)
    inter = dipolar_correlation(x, [L] * 3, [0, 1], [0, 1], lags, np.arange(20), 5.0, same_molecule=np.array([0, 0]))
    assert np.all(inter["g_A6"] == 0)


def followed_free_walkers(u, a, R):
    """G^n(u) of free walkers that start in the shell [a, R] and are followed; u = D' t / a^2.

    One end of the pair is restricted to the shell (origin), the other is not (lag): the Fourier transform of
    r^-3 Y2m on the shell is -4 pi Y2m(k) F(k), over all space -4 pi Y2m(k) / 3, so by Parseval
    G^n(t) = int k^2 exp(-D' k^2 t) F(k) dk / [(pi/2)(a^-3 - R^-3)], F(k) = j1(ka)/(ka) - j1(kR)/(kR).
    """
    k = np.linspace(1e-6, np.sqrt(60 / u), 400_001) / a
    F = spherical_jn(1, k * a) / (k * a) - spherical_jn(1, k * R) / (k * R)
    return np.trapezoid(k**2 * np.exp(-u * (k * a) ** 2) * F, k) / (np.pi / 2 * (a**-3 - R**-3))


def test_free_walkers_follow_the_shell_model():
    rng = np.random.default_rng(4)
    n, L, a, R, D = 2000, 20.0, 1.0, 4.0, 0.5
    u = np.geomspace(0.005, 0.5, 8)                                     # D' t / a^2 with D' = 2D
    x, origins = independent_walkers(rng, 200, n, L, u * a**2 / (2 * D), D)
    atoms = np.arange(n)
    res = dipolar_correlation(x, [L] * 3, atoms, atoms, np.arange(9), origins, R, r_min_A=a)
    m, err = mean_and_error(res["g_A6"][0])
    g0 = 4 * np.pi * (n - 1) / L**3 / 3 * (a**-3 - R**-3)
    expected = g0 * np.array([followed_free_walkers(v, a, R) for v in u])
    assert np.all(np.abs(m[1:] - expected) < 3 * err[1:])


def test_block_error_matches_scatter_of_repetitions():
    n, L, lag_u = 1000, 16.0, 0.02
    means, errors = [], []
    for seed in range(10):
        x, origins = independent_walkers(np.random.default_rng(100 + seed), 50, n, L, [lag_u / 2], 1.0)
        g = dipolar_correlation(x, [L] * 3, np.arange(n), np.arange(n), [0, 1], origins, 4.0, r_min_A=1.0)
        m, err = mean_and_error(g["g_A6"][0])
        means.append(m)
        errors.append(err)
    ratio = np.sqrt(np.mean(np.square(errors), 0)) / np.std(means, 0, ddof=1)
    assert np.all((ratio > 0.5) & (ratio < 2)), ratio
    assert g["g_A6"].shape == (1, N_BLOCKS, 2)
