"""Degenerate inputs to Voronoi, cutoff resolution, S(q) and friends (#72)."""

import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from amorphgen.analysis import StructureAnalyser
from amorphgen.analysis.cutoff import check_rmax, half_lattice_vector, resolve_cutoffs
from amorphgen.analysis.rdf import compute_rdf, compute_structure_factor_direct
from amorphgen.analysis.robustness import compute_cutoff_robustness
from amorphgen.analysis.structure import format_connectivity_report
from amorphgen.analysis.vibrations import compute_vibrational_dos
from amorphgen.analysis.voronoi import compute_voronoi


def _fcc():
    return bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)


# ── Voronoi ──────────────────────────────────────────────────────────────────

def test_coincident_atoms_exclude_the_structure_with_a_warning():
    doubled = _fcc()
    doubled += Atoms("Cu", positions=[doubled.positions[0]])
    with pytest.warns(UserWarning, match="structure 0 .*coincident atoms"):
        result = compute_voronoi([doubled, _fcc()])
    assert [s["tessellation_succeeded"] for s in result["per_structure"]] == [False, True]
    assert result["distribution"] == {(0, 12, 0, 0): 32}


def test_an_atom_on_another_atoms_periodic_image_counts_as_coincident():
    atoms = _fcc()
    atoms += Atoms("Cu", positions=[atoms.positions[0] + atoms.cell[0]])
    with pytest.warns(UserWarning, match="coincident atoms"):
        assert compute_voronoi([atoms])["total_atoms"] == 0


def test_a_zero_length_periodic_vector_excludes_the_structure():
    slab = fcc111("Cu", size=(2, 2, 3), a=3.6)
    slab.pbc = True                                  # cell[2] has zero length
    with pytest.warns(UserWarning, match="zero-length or linearly dependent"):
        result = compute_voronoi([slab])
    assert result["total_atoms"] == 0
    assert result["per_structure"][0]["tessellation_succeeded"] is False


@pytest.mark.parametrize("vacuum", [None, 6.0])
def test_images_follow_pbc(vacuum):
    # periodic in x and y only (with no vacuum the z vector has zero length):
    # the middle layer of a three-layer slab is enclosed, as in the bulk, and
    # the two surface layers face the open z direction
    slab = fcc111("Cu", size=(2, 2, 3), a=3.6, vacuum=vacuum)
    assert list(slab.pbc) == [True, True, False]
    assert compute_voronoi([slab])["distribution"] == {(0, 12, 0, 0): 4}


def test_a_molecule_without_a_bounded_cell_warns():
    molecule = Atoms("Cu5", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5],
                                       [2.5, 2.5, 2.5]])
    with pytest.warns(UserWarning, match="no bounded cell"):
        result = compute_voronoi([molecule])
    assert result["total_atoms"] == 0


# ── Cutoff resolution ────────────────────────────────────────────────────────

def test_cutoff_tables_cover_every_frames_species():
    lone = Atoms("Si", positions=[[5, 5, 5]], cell=[10] * 3, pbc=True)
    bonded = Atoms("SiO", positions=[[5, 5, 5], [6.6, 5, 5]], cell=[10] * 3, pbc=True)
    cutoffs, _ = resolve_cutoffs([lone, bonded], {"default": 2.0, "Si-Si": 2.5})
    assert cutoffs == {"O-O": 2.0, "O-Si": 2.0, "Si-Si": 2.5}
    with pytest.warns(UserWarning, match="different compositions"):
        sa = StructureAnalyser([lone, bonded], cutoff={"default": 2.0, "Si-Si": 2.5})
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # no "no cutoff for pair"
        cn = sa.coordination()
    assert cn["Si-O"]["per_structure"] == [0.0, 1.0]


@pytest.mark.parametrize("base", ["auto", "auto-rdf"])
def test_an_auto_base_takes_a_later_pair_from_its_own_composition(base):
    lone = Atoms("Si", positions=[[5, 5, 5]], cell=[10] * 3, pbc=True)
    bonded = Atoms("SiO", positions=[[5, 5, 5], [6.6, 5, 5]], cell=[10] * 3, pbc=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")             # auto-rdf: no g(r) minimum here
        mixed, _ = resolve_cutoffs([lone, bonded], {"default": base, "Si-Si": 2.5})
        alone, _ = resolve_cutoffs([bonded], base)
    assert mixed == {"O-O": alone["O-O"], "O-Si": alone["O-Si"], "Si-Si": 2.5}
    assert mixed["O-Si"] < 3.5                      # not the blanket fallback


def test_an_override_for_a_later_frames_pair_is_applied_without_a_warning():
    lone = Atoms("Si", positions=[[5, 5, 5]], cell=[10] * 3, pbc=True)
    bonded = Atoms("SiO", positions=[[5, 5, 5], [6.6, 5, 5]], cell=[10] * 3, pbc=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cutoffs, _ = resolve_cutoffs([lone, bonded], {"default": 2.0, "O-Si": 1.8})
    assert cutoffs["O-Si"] == 1.8


# ── rmax in skewed cells ─────────────────────────────────────────────────────

def _skewed():
    return Atoms("Ar2", positions=[[0, 0, 0], [6, 2, 6]],
                 cell=[[12, 0, 0], [11, 4, 0], [0, 0, 12]], pbc=True)


def test_half_lattice_vector_finds_the_shortest_lattice_vector():
    assert half_lattice_vector(bulk("NaCl", "rocksalt", a=5.64, cubic=True)) == pytest.approx(2.82)
    # cell vectors of 12, 11.7 and 12 A; their difference (-1, 4, 0) is 4.1 A
    assert half_lattice_vector(_skewed()) == pytest.approx(np.hypot(1, 4) / 2)
    sheared = Atoms(cell=[[6, 0, 0], [6, 6, 0], [0, 0, 6]], pbc=True)   # a cubic lattice
    assert half_lattice_vector(sheared) == pytest.approx(3.0)


def test_auto_rmax_stays_inside_a_skewed_cell():
    result = compute_rdf([_skewed()], sigma=0, nbins=20)
    assert result["r"][-1] < half_lattice_vector(_skewed())


def test_an_explicit_rmax_past_the_shortest_lattice_vector_warns():
    with pytest.warns(UserWarning, match="half the shortest cell"):
        check_rmax([_skewed()], 5.75)


# ── Smaller ones ─────────────────────────────────────────────────────────────

def test_direct_sq_rejects_a_cell_free_molecule():
    molecule = Atoms("Ar2", positions=[[0, 0, 0], [3, 0, 0]])
    with pytest.raises(ValueError, match="structure 0 has no 3D cell"):
        compute_structure_factor_direct([molecule], n_bootstrap=0)


def test_direct_sq_rejects_an_empty_structure():
    with pytest.raises(ValueError, match="structure 1 has no atoms"):
        compute_structure_factor_direct([bulk("Cu", cubic=True), Atoms(cell=[5] * 3, pbc=True)],
                                        n_bootstrap=0)


def test_vibrational_dos_with_a_subnormal_sigma_raises():
    from ase.calculators.calculator import Calculator, all_changes

    class Flat(Calculator):
        """No restoring force: every mode has zero frequency."""

        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}

    atoms = Atoms("Ar", positions=[[0, 0, 0]], cell=[5] * 3, pbc=True)
    with pytest.raises(ValueError, match="sigma is too small"):
        compute_vibrational_dos([atoms], calculator=Flat(), sigma=1e-320)


def test_cutoff_robustness_of_an_empty_structure_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # numpy 1.24: elementwise == FutureWarning
        compute_cutoff_robustness([Atoms(cell=[5] * 3, pbc=True),
                                   bulk("NaCl", "rocksalt", a=5.64)], 3.0, lambda a, b: 3.0)


def test_connectivity_report_without_cation_sites_still_says_why_no_interval():
    report = {"cations": ["Si"], "anion": "O", "n_links": 0,
              "link_percent": {"corner": 0.0, "edge": 0.0, "face": 0.0},
              "cation_edge_or_face_percent": 0.0, "per_species": {},
              "per_structure_edge_percent": [None, None],
              "uncertainty": {"sem": None}}
    assert "SEM/t interval unavailable" in format_connectivity_report(report)
