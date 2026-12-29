# Symmetry-equivalent groups: detection and split of the relaxation rate

Status: design of 2026-12-21 (work package WP15 of `PLAN.md`, then WP5 and WP6). Calls:
[api-examples.md](api-examples.md), section 6. Not implemented yet.

## What a group is

A group is a set of atoms of one nucleus in one residue that are equivalent in the bond graph of the
molecule: the three methyl groups of a triethylphosphonium cation give one group of 9 ¹H, the three
methylene groups one group of 6 ¹H, the proton on phosphorus a group of 1.

The 2023 workflow declared this by hand: one representative atom per group and a weight
(`sel_h_cat = ['HP1', 'HX1', 'HC1']`, `coeff_dict = {'HP1': 1/16, 'HX1': 6/16, 'HC1': 9/16}`).
1.0 finds the groups and the weights itself.

## Detection (RDKit)

1. Take one molecule of each residue of the config. Its atoms need an element and bonds.
   - Elements: from the topology. If the topology has none, from the mass (nearest standard atomic
     mass, tolerance 0.5 u). Particles without an element (Drude particles, virtual sites) are left
     out. They are never spins.
   - Bonds: from the topology (PSF, TPR, DATA, PRMTOP). Bonds are never guessed from distances.
2. Build an RDKit molecule from this graph: one atom per element, one single bond per topology bond,
   no sanitisation (force-field topologies have no bond orders, and none are needed).
3. `Chem.CanonicalRankAtoms(mol, breakTies=False)` gives one rank per atom. Atoms with equal rank are
   one group. This is a colour refinement of the Weisfeiler-Lehman type on the bond graph.
4. Keep the groups of the NMR nuclei of the config (`pairs`).

Names, built from the graph: the heavy neighbour, the spin element and the number of such spins on
that neighbour: `CH3`, `CH2`, `PH`, `CF3`, `OH2`. A spin that is a heavy atom gets its element: `P`.
Two groups with the same name get the letters `a`, `b`, ... in the order of the topology. Names are
unique in the system.

Refused, with the reason and the remedy in the message:

- a topology without bonds ("give a topology with bonds, or declare the groups by atom name");
- an atom whose element cannot be assigned;
- a declared pattern that matches no atom, or a spin atom that is in no declared group or in two.

The user can replace the detection for one residue by own groups (atom-name patterns). A declared
residue is used as written: every spin atom of it must match exactly one pattern.

Limit, stated in the manual: the graph gives constitutional equivalence. Diastereotopic atoms are in
one group. The total rate does not depend on the grouping. Only the split does.

## What is computed

For an observed group a (nucleus I, N_a spins per molecule) and a partner group b (nucleus S):

    G^ab(t) = (1 / N_a,total) < Σ_{i in a} Σ_{j in b}  P2(cos θ_ij(t)) / (r_ij(0)³ r_ij(t)³) >

- The trajectory stage is called once for each pair of groups, with the atom indices of the two
  groups. `dipolar_correlation` does not know groups.
- The pair sum is symmetric. The reverse direction (b observed) is the same sum times N_a/N_b. It is
  not computed a second time. This also holds for unlike nuclei: H-F and F-H are one computation.
  (0.1 computed them separately, each from 10 reference residues. On the test system at 298 K the
  two correlation times τ_G are 150 and 157 ps. They must be equal.)
- Each row of the per-temperature file is one (observed group, partner group, contribution). The
  file holds the number of spins of each group.

## How the rates combine

    rate of group a:              R1^a(ω)  = Σ_b R1^ab(ω)                (sum over partner groups, intra + inter)
    rate of nucleus I:            R1^I(ω)  = Σ_a (N_a / N_I) R1^a(ω)     (population-weighted mean)
    share of observed group a:    (N_a / N_I) R1^a(ω)
    share of partner group b:     Σ_a (N_a / N_I) R1^ab(ω)

- Each R1^ab uses the same formulas as a pair of nuclei (like or unlike spins), with its own G^ab(0),
  its own d_ab and its own difference function. D' is the same for all groups of two residues.
- The nucleus rate is **defined** as the weighted sum of the group terms. So the shares add up to it
  exactly, in every split.
- The long-time tail of the Hwang-Freed model does not depend on d:
  `G(0) G^n_HF → 4πρ_S / (18 √π (D't)^(3/2))`. It is additive in the partner density. So the sum of
  the group models and the model of the summed function agree at low frequency. Test: the nucleus
  rate with groups equals the rate without groups inside 0.5 %.
- The convergence checks act on the sum over the groups of a nucleus pair. A group of one spin is
  too noisy for its own check. The error bar of each group term is reported.
- Meaning of a group rate: the initial rate after a non-selective perturbation (field cycling,
  non-selective inversion recovery). The like-spin formula contains the cross-relaxation between the
  groups for this case. Later the groups exchange magnetisation, and the decays approach each other.
  The library does not model this. A measured rate of the total ¹H signal is compared with the
  nucleus rate, a rate of a resolved line with the group rate.

## Old tables (0.1, MDorado)

- Intramolecular tables are stored per observed group (`intra_HH_cat_HC1_total.dat`), already
  multiplied by the population fraction. The converter divides by it.
- Intermolecular tables hold only the weighted sum over the groups (`..._major.dat`). A split of the
  inter part by group is refused for these tables, with this reason. The new trajectory stage
  writes all group pairs.

## Tests

1. Detection on graphs built in memory: ethanol (CH3, CH2, OH), a tetrahedral cation with three
   ethyl arms and one H on the centre (1, 6, 9 ¹H), bis(trifluoromethylsulfonyl)imide (6 F in one
   group), water (2 H in one group), a molecule with two different CH2 groups (names `CH2a`, `CH2b`).
2. A graph with extra particles without element (Drude, virtual site) gives the same groups.
3. A topology without bonds raises. A declared pattern that misses an atom raises and names it.
4. On the test system: the groups of the real topology are 1, 6, 9 ¹H, 1 ³¹P and 6 ¹⁹F.
5. Split: the shares add up to the nucleus rate (exact). The nucleus rate with groups equals the
   rate without groups inside 0.5 %.
