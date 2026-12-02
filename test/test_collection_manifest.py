"""A re-collected final/ directory holds only the current ensemble (#89)."""

import json

import pytest
from ase.build import bulk
from ase.io import write

from amorphgen import cli
from amorphgen.analysis import StructureAnalyser
from amorphgen.pipeline.random_gen import _FORMAT_MAP


@pytest.fixture
def runs(tmp_path):
    """Three finished runs; run_0001 carries relaxation metadata."""
    root = tmp_path / "runs"
    for k in range(3):
        run = root / f"run_{k:04d}"
        run.mkdir(parents=True)
        atoms = bulk("Cu", cubic=True)
        write(run / "final_amorphous.xyz", atoms)
        if k == 1:
            atoms.info.update(relaxation_attempted=True, relaxation_converged=True)
            from amorphgen.utils.relaxation import write_relaxation_metadata
            write(run / "final_amorphous.xyz", atoms)
            write_relaxation_metadata(run / "final_amorphous.xyz", atoms)
    return root


def _collect(runs, final, members, output_format="xyz", prefix="hybrid"):
    cli._collect_ensemble_final(
        quench_dir=str(runs), final_dir=str(final), output_format=output_format,
        prefix=prefix, fmt_map=_FORMAT_MAP, flat_single_run=False,
        snapshot_files=[f"snapshot_{k:04d}.xyz" for k in members])


def _names(final):
    return sorted(p.name for p in final.iterdir() if p.name != cli._COLLECTED_MANIFEST)


def test_a_shrunk_selection_leaves_only_the_current_members(runs, tmp_path):
    final = tmp_path / "final"
    _collect(runs, final, [0, 1])
    _collect(runs, final, [0])
    assert _names(final) == ["hybrid_0000.xyz"]
    assert len(StructureAnalyser(str(final)).atoms_list) == 1


def test_changed_members_drop_the_old_ones_and_their_sidecars(runs, tmp_path):
    final = tmp_path / "final"
    _collect(runs, final, [0, 1])
    assert "hybrid_0001.xyz.relaxation.json" in _names(final)
    _collect(runs, final, [2])
    assert _names(final) == ["hybrid_0002.xyz"]


def test_repeated_collection_is_stable(runs, tmp_path):
    final = tmp_path / "final"
    _collect(runs, final, [0, 1, 2])
    first = _names(final)
    _collect(runs, final, [0, 1, 2])
    assert _names(final) == first
    manifest = json.loads((final / cli._COLLECTED_MANIFEST).read_text())
    assert sorted(manifest["files"]) == first


@pytest.mark.parametrize("output_format, prefix, expected", [
    ("vasp", "hybrid", ["hybrid_0000.vasp", "hybrid_0001.vasp"]),
    ("xyz", "mq", ["mq_0000.xyz", "mq_0001.xyz"]),
])
def test_a_changed_format_or_prefix_replaces_the_old_files(runs, tmp_path, output_format,
                                                           prefix, expected):
    final = tmp_path / "final"
    _collect(runs, final, [0, 1])
    _collect(runs, final, [0, 1], output_format=output_format, prefix=prefix)
    assert [n for n in _names(final) if not n.endswith(".relaxation.json")] == expected
    assert len(StructureAnalyser(str(final)).atoms_list) == 2


def test_a_sidecar_of_a_replaced_file_without_metadata_is_dropped(runs, tmp_path):
    final = tmp_path / "final"
    _collect(runs, final, [1])
    assert (final / "hybrid_0001.xyz.relaxation.json").exists()
    write(runs / "run_0001" / "final_amorphous.xyz", bulk("Ag", cubic=True))   # no metadata now
    (runs / "run_0001" / "final_amorphous.xyz.relaxation.json").unlink()
    _collect(runs, final, [1])
    assert _names(final) == ["hybrid_0001.xyz"]


def test_files_the_collector_did_not_write_are_kept(runs, tmp_path):
    final = tmp_path / "final"
    final.mkdir()
    (final / "notes.txt").write_text("mine")
    _collect(runs, final, [0, 1])
    _collect(runs, final, [0])
    assert (final / "notes.txt").read_text() == "mine"


def test_leftovers_from_an_older_collection_are_kept_with_a_warning(runs, tmp_path):
    final = tmp_path / "final"
    final.mkdir()
    write(final / "hybrid_0005.xyz", bulk("Cu", cubic=True))   # no manifest: v1.0.0
    with pytest.warns(UserWarning, match="also holds hybrid_0005.xyz"):
        _collect(runs, final, [0])
    assert (final / "hybrid_0005.xyz").exists()
    with pytest.warns(UserWarning, match="also holds hybrid_0005.xyz"):
        _collect(runs, final, [0])
