"""What is simulated and which nuclei interact.

For now: the symmetry-equivalent groups of the spins of one molecule (specs/equivalent-groups.md).
"""
from fnmatch import fnmatch

import numpy as np
from MDAnalysis.exceptions import NoDataError

NUCLEI = ("H", "F", "P")


def equivalent_groups(atoms, nuclei=NUCLEI, declared=None):
    """Find the symmetry-equivalent groups of the spins in one molecule.

    Atoms of one element that are equivalent in the bond graph form one group: RDKit canonical ranks
    without tie breaking (``Chem.CanonicalRankAtoms(mol, breakTies=False)``) on the graph of the
    topology. A group is named after the heavy neighbour, the spin element and the number of such spins
    on that neighbour (``CH3``, ``CH2``, ``PH``, ``CF3``, ``OH2``); a spin with no or several neighbours
    gets its element (``P``). Equal names get ``a``, ``b``, ... in topology order.

    Elements come from the topology, else from the mass (nearest standard atomic weight within 0.5 u).
    Particles lighter than 0.5 u without element (Drude particles, virtual sites) are left out.
    The graph gives constitutional equivalence: diastereotopic atoms share a group.

    Parameters
    ----------
    atoms : MDAnalysis.AtomGroup
        Atoms of one molecule, with bonds in the topology.
    nuclei : sequence of str
        Elements of the spins to group.
    declared : dict, optional
        Own groups that replace the detection: group name -> atom-name pattern or list of patterns
        (``fnmatch``, e.g. ``{"PH": "HP*", "ethyl": ["HX*", "HC*"]}``). Bonds are then not needed.
        Every spin atom must match exactly one group.

    Returns
    -------
    dict of str to numpy.ndarray
        Group name -> atom indices (``atoms.indices``), in topology order.

    Raises
    ------
    ValueError
        No bonds, an atom without assignable element, or declared groups that miss, overlap or mix
        nuclei; the message names the atoms.
    """
    symbols, keep = _elements(atoms)
    real = atoms[keep]
    symbols = symbols[keep]
    is_spin = np.isin(symbols, nuclei)
    if declared is not None:
        return _declared_groups(real[is_spin], symbols[is_spin], declared)

    index = {ix: k for k, ix in enumerate(real.indices)}
    try:
        bonds = [(index[i], index[j]) for i, j in real.bonds.indices if i in index and j in index]
    except NoDataError:  # the topology has no bonds at all
        bonds = []
    if len(real) > 1 and not bonds:
        raise ValueError(f"residue {_resname(atoms)}: no bonds in the topology. Symmetry-equivalent "
                         "groups need bonds: give a topology with bonds (PSF, TPR, ...) or declare the "
                         "groups by atom name.")

    ranks = _ranks(symbols, bonds)
    neighbours = [[] for _ in symbols]
    for i, j in bonds:
        neighbours[i].append(j)
        neighbours[j].append(i)

    groups = {}  # rank -> members, in topology order of the first member
    for k in np.flatnonzero(is_spin):
        groups.setdefault(ranks[k], []).append(k)
    names = [_name(m[0], symbols, neighbours) for m in groups.values()]
    out = {}
    for k, (name, members) in enumerate(zip(names, groups.values())):
        if names.count(name) > 1:
            name += "abcdefghijklmnopqrstuvwxyz"[names[:k].count(name)]
        out[name] = real.indices[members]
    return out


def _elements(atoms):
    """Return the element symbol of each atom and the mask of atoms that have one."""
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    known = {table.GetElementSymbol(z): z for z in range(1, 119)}
    weights = np.array([table.GetAtomicWeight(z) for z in range(1, 119)])
    try:
        symbols = np.array([e.strip().capitalize() for e in atoms.elements], dtype=object)
    except NoDataError:  # no elements in the topology
        symbols = np.full(len(atoms), "", dtype=object)
    for k in np.flatnonzero(~np.isin(symbols, list(known))):
        mass = atoms[k].mass if hasattr(atoms, "masses") else np.nan
        if mass < 0.5:  # Drude particle, virtual site: not a spin
            symbols[k] = ""
            continue
        z = np.abs(weights - mass).argmin()
        if not abs(weights[z] - mass) < 0.5:
            raise ValueError(f"atom {atoms[k].name} (index {atoms[k].index}, mass {mass} u): no element "
                             "in the topology and no standard atomic weight within 0.5 u.")
        symbols[k] = table.GetElementSymbol(int(z) + 1)
    return symbols, symbols != ""


def _ranks(symbols, bonds):
    """Return the RDKit canonical rank of each atom without tie breaking."""
    from rdkit import Chem

    mol = Chem.RWMol()
    for s in symbols:
        mol.AddAtom(Chem.Atom(str(s)))
    for i, j in bonds:
        mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    mol.UpdatePropertyCache(strict=False)  # no sanitisation: force-field graphs carry no bond orders
    Chem.FastFindRings(mol)
    return list(Chem.CanonicalRankAtoms(mol, breakTies=False))


def _name(k, symbols, neighbours):
    """Name the group of spin *k* after its neighbour: CH3, CH2, PH, CF3; its element if not one neighbour."""
    if len(neighbours[k]) != 1:
        return symbols[k]
    heavy = neighbours[k][0]
    n = sum(symbols[j] == symbols[k] for j in neighbours[heavy])
    return f"{symbols[heavy]}{symbols[k]}{n if n > 1 else ''}"


def _declared_groups(spins, symbols, declared):
    """Return the declared groups of the spin atoms; refuse misses, overlaps and mixed nuclei."""
    match = {name: np.array([any(fnmatch(a, p) for p in ([pats] if isinstance(pats, str) else pats))
                             for a in spins.names], dtype=bool)
             for name, pats in declared.items()}
    count = np.sum(list(match.values()), axis=0) if match else np.zeros(len(spins), int)
    problems = [f"group {n} matches no spin atom" for n, m in match.items() if not m.any()]
    problems += [f"group {n} mixes the nuclei {', '.join(sorted(set(symbols[m])))}"
                 for n, m in match.items() if len(set(symbols[m])) > 1]
    if (count == 0).any():
        problems.append(f"the atoms {', '.join(spins.names[count == 0])} are in no group")
    if (count > 1).any():
        problems.append(f"the atoms {', '.join(spins.names[count > 1])} are in several groups")
    if problems:
        raise ValueError(f"declared groups of residue {_resname(spins)}: "
                         + "; ".join(problems) + ".")
    return {n: spins.indices[m] for n, m in match.items()}


def _resname(atoms):
    """Return the residue name of *atoms* for a message, or '?'."""
    return atoms.resnames[0] if len(atoms) and hasattr(atoms, "resnames") else "?"
