"""Symmetry-equivalent groups from the bond graph (specs/equivalent-groups.md, tests 1 to 4)."""
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

from md2nmrdp.system import equivalent_groups

TOPOLOGY = Path("/data_2/ptc/emock/projects/4_phosphor_alkyl_il/p222h_ntf2/forcefield/p222h_ntf2.psf")
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "P": 30.974, "S": 32.06, "": 0.4}


def molecule(atoms, bonds, elements=True):
    """Build one residue from (name, element) pairs and bonds; elements also as masses."""
    names, symbols = zip(*atoms)
    u = mda.Universe.empty(len(atoms), trajectory=False)
    u.add_TopologyAttr("names", names)
    u.add_TopologyAttr("resnames", ["MOL"])
    u.add_TopologyAttr("masses", [MASS[s] for s in symbols])
    if elements:
        u.add_TopologyAttr("elements", symbols)
    if bonds:
        u.add_bonds(bonds)
    return u.atoms


def sizes(groups):
    return {name: len(ix) for name, ix in groups.items()}


def ethanol():
    atoms = [("C1", "C"), ("C2", "C"), ("O", "O")] + [(f"H{k}", "H") for k in range(1, 7)]
    return atoms, [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (1, 6), (1, 7), (2, 8)]


def cation():
    """Tetrahedral centre with one H and three ethyl arms (1, 6, 9 1H)."""
    atoms, bonds = [("P31", "P"), ("HP1", "H")], [(0, 1)]
    for arm in range(3):
        c1, c2 = len(atoms), len(atoms) + 1
        atoms += [(f"CX{arm}", "C"), (f"CC{arm}", "C")]
        atoms += [(f"HX{2 * arm + k}", "H") for k in (1, 2)] + [(f"HC{3 * arm + k}", "H") for k in (1, 2, 3)]
        bonds += [(0, c1), (c1, c2), (c1, c2 + 1), (c1, c2 + 2), (c2, c2 + 3), (c2, c2 + 4), (c2, c2 + 5)]
    return atoms, bonds


def test_ethanol():
    groups = equivalent_groups(molecule(*ethanol()))
    assert {k: list(v) for k, v in groups.items()} == {"CH3": [3, 4, 5], "CH2": [6, 7], "OH": [8]}


def test_tetrahedral_cation():
    assert sizes(equivalent_groups(molecule(*cation()))) == {"P": 1, "PH": 1, "CH2": 6, "CH3": 9}


def test_bistriflimide():
    atoms = [("N", "N"), ("S1", "S"), ("S2", "S")] + [(f"O{k}", "O") for k in range(4)]
    atoms += [("C1", "C"), ("C2", "C")] + [(f"F{k}", "F") for k in range(1, 7)]
    bonds = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6), (1, 7), (2, 8)]
    bonds += [(7, 9), (7, 10), (7, 11), (8, 12), (8, 13), (8, 14)]
    assert sizes(equivalent_groups(molecule(atoms, bonds))) == {"CF3": 6}


def test_water():
    groups = equivalent_groups(molecule([("OW", "O"), ("HW1", "H"), ("HW2", "H")], [(0, 1), (0, 2)]))
    assert {k: list(v) for k, v in groups.items()} == {"OH2": [1, 2]}


def test_two_different_methylenes_get_letters():
    atoms = [("C1", "C"), ("C2", "C"), ("C3", "C"), ("O", "O")] + [(f"H{k}", "H") for k in range(1, 9)]
    bonds = [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (0, 6), (1, 7), (1, 8), (2, 9), (2, 10), (3, 11)]
    groups = equivalent_groups(molecule(atoms, bonds))
    assert {k: list(v) for k, v in groups.items()} == {"CH3": [4, 5, 6], "CH2a": [7, 8], "CH2b": [9, 10],
                                                      "OH": [11]}


@pytest.mark.parametrize("elements", [True, False])
def test_drude_particles_and_virtual_sites_are_left_out(elements):
    atoms, bonds = cation()
    heavy = [k for k, (_, s) in enumerate(atoms) if s != "H"]
    for k in heavy:                                      # one Drude particle per heavy atom, bonded to it
        bonds.append((k, len(atoms)))
        atoms.append((f"D{atoms[k][0]}", ""))
    atoms.append(("LP", ""))                             # virtual site without bonds
    plain = equivalent_groups(molecule(*cation()))
    groups = equivalent_groups(molecule(atoms, bonds, elements=elements))
    assert {k: list(v) for k, v in groups.items()} == {k: list(v) for k, v in plain.items()}


def test_no_bonds_is_refused():
    with pytest.raises(ValueError, match="no bonds"):
        equivalent_groups(molecule(cation()[0], []))


def test_atom_without_element_is_refused():
    u = molecule(*ethanol(), elements=False)
    u.universe.atoms[2].mass = 15.03                     # united-atom CH3: no element within 0.5 u
    with pytest.raises(ValueError, match="O .*no element"):
        equivalent_groups(u)


def test_declared_groups_replace_detection_without_bonds():
    groups = equivalent_groups(molecule(cation()[0], []), declared={"PH": "HP*", "ethyl": ["HX*", "HC*"],
                                                                    "P": "P31"})
    assert sizes(groups) == {"PH": 1, "ethyl": 15, "P": 1}


def test_declared_groups_name_what_is_wrong():
    atoms = molecule(*cation())
    with pytest.raises(ValueError, match="HP1 are in no group"):
        equivalent_groups(atoms, declared={"CH2": "HX*", "CH3": "HC*", "P": "P31"})
    with pytest.raises(ValueError, match="group X matches no spin atom"):
        equivalent_groups(atoms, declared={"all": ["H*", "P31"], "X": "Q*"})
    with pytest.raises(ValueError, match="HX1, HX2.* in several groups"):
        equivalent_groups(atoms, declared={"a": "H*", "b": "HX*", "P": "P31"})
    with pytest.raises(ValueError, match="mixes the nuclei H, P"):
        equivalent_groups(atoms, declared={"all": ["H*", "P*"]})


@pytest.mark.skipif(not TOPOLOGY.exists(), reason="topology of the test system not available")
def test_real_topology():
    u = mda.Universe(str(TOPOLOGY), topology_format="PSF")
    cation, anion = (u.select_atoms(f"resname {r}").residues[0].atoms for r in ("TEP", "NTF2"))
    assert sizes(equivalent_groups(cation)) == {"P": 1, "PH": 1, "CH2": 6, "CH3": 9}
    assert sizes(equivalent_groups(anion)) == {"CF3": 6}
