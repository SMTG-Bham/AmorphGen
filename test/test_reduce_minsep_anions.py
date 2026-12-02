"""reduce-minsep retries soften every anion-anion floor, never a bond (#71)."""

import pytest

from amorphgen.pipeline.random_gen import _MINSEP_REDUCE_FACTOR, _reduce_nonbonded_minsep
from amorphgen.utils.radii import auto_target_cn, default_minsep, format_auto_derive_summary


def _floors(composition):
    symbols = [s for s, n in composition.items() for _ in range(n)]
    target_cn = auto_target_cn(composition)[0]
    return default_minsep(symbols, target_cn=target_cn), target_cn


@pytest.mark.parametrize("composition, softened", [
    ({"Bi": 2, "O": 2, "Cl": 2}, {"Bi-Bi", "Cl-Cl", "O-O", "Cl-O"}),          # oxyhalide
    ({"La": 2, "O": 2, "S": 1}, {"La-La", "O-O", "S-S", "O-S"}),              # oxysulfide
    ({"Si": 2, "N": 2, "O": 1}, {"Si-Si", "N-N", "O-O", "N-O"}),              # oxynitride
    ({"Li": 3, "P": 1, "O": 4}, {"Li-Li", "P-P", "O-O"}),                     # P-O is a bond
    ({"Na": 2, "S": 1, "O": 4}, {"Na-Na", "S-S", "O-O"}),                     # S-O is a bond
    ({"C": 10, "H": 5}, {"C-C", "H-H"}),                                      # C-H is a bond
])
def test_anion_pairs_are_softened_and_bonds_are_not(composition, softened):
    floors, _ = _floors(composition)
    reduced = _reduce_nonbonded_minsep(floors, _MINSEP_REDUCE_FACTOR, composition)
    assert set(reduced) == set(floors)
    assert softened <= set(floors)
    for pair, floor in floors.items():
        factor = _MINSEP_REDUCE_FACTOR if pair in softened else 1.0
        assert reduced[pair] == pytest.approx(floor * factor), pair


def test_the_summary_labels_an_oxyhalide_anion_pair_as_packing():
    composition = {"Bi": 2, "O": 2, "Cl": 2}
    floors, target_cn = _floors(composition)
    line = format_auto_derive_summary(composition, target_cn, floors, 7.0, 6.0)
    assert f"Cl-O:{floors['Cl-O']:.2f} anion-pack" in line
    assert "Bi-O" in line and "Bi-O:" + f"{floors['Bi-O']:.2f} anion-pack" not in line
