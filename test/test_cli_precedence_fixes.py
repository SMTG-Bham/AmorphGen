"""CLI flag precedence and calculator loader fixes (#70)."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from ase import Atoms
from ase.build import bulk
from ase.io import write

from amorphgen_test_helpers import run_cli


# ── random-gen: a typed flag beats YAML even at its parser default ─────────

def _random_gen(tmp_path, monkeypatch, random_gen_yaml, flags):
    from amorphgen.pipeline import random_gen

    generate = Mock(return_value=[])
    monkeypatch.setattr(random_gen, "_batch_random_unlocked", generate)
    arguments = ["--random-gen", "--composition", "Si=4", "-o", tmp_path / "out", *flags]
    if random_gen_yaml is not None:
        config = tmp_path / "random.yaml"
        config.write_text(yaml.safe_dump({"random_gen": random_gen_yaml}))
        arguments += ["--config", config]
    run_cli(monkeypatch, arguments)
    return generate.call_args.kwargs


@pytest.mark.parametrize("random_gen_yaml", [None, {"cell_filter": "none"}],
                         ids=["no-yaml", "yaml"])
def test_typed_parser_default_cell_filter_wins(tmp_path, monkeypatch, random_gen_yaml):
    kwargs = _random_gen(tmp_path, monkeypatch, random_gen_yaml, ["-C", "FrechetCellFilter"])
    assert kwargs["cell_filter"] == "FrechetCellFilter"


@pytest.mark.parametrize("random_gen_yaml, expected", [
    (None, "cubic"), ({"cell_filter": "none"}, "none")], ids=["no-yaml", "yaml"])
def test_untyped_cell_filter_still_follows_yaml_then_cubic(
        tmp_path, monkeypatch, random_gen_yaml, expected):
    assert _random_gen(tmp_path, monkeypatch, random_gen_yaml, [])["cell_filter"] == expected


def test_typed_parser_default_dmax_factor_wins(tmp_path, monkeypatch):
    kwargs = _random_gen(tmp_path, monkeypatch, {"dmax_factor": 1.3}, ["--dmax-factor", "1.5"])
    assert kwargs["dmax_factor"] == 1.5


def test_untyped_dmax_factor_still_follows_yaml(tmp_path, monkeypatch):
    assert _random_gen(tmp_path, monkeypatch, {"dmax_factor": 1.3}, [])["dmax_factor"] == 1.3


# ── MeltQuenchPipeline: the legacy mace_model alias ─────────────────────────

def _pipeline_model(tmp_path, override):
    from amorphgen.pipeline.run_pipeline import MeltQuenchPipeline

    source = tmp_path / "in.xyz"
    write(source, bulk("Cu"))
    return MeltQuenchPipeline(str(source), work_dir=str(tmp_path / "w"),
                              cfg_override=override).cfg["model"]


def test_mace_model_alias_selects_the_model(tmp_path):
    assert _pipeline_model(tmp_path, {"mace_model": "chgnet"}) == "chgnet"


def test_model_beats_the_mace_model_alias(tmp_path):
    assert _pipeline_model(tmp_path, {"model": "sevennet", "mace_model": "chgnet"}) == "sevennet"


def test_without_the_alias_the_default_model_stays(tmp_path):
    assert _pipeline_model(tmp_path, {}) == "mace-mpa-0"


# ── MACE loader: an explicit head still strips the name's :head suffix ──────

@pytest.fixture
def mace(monkeypatch):
    fake = SimpleNamespace(mace_mp=Mock(name="mace_mp"),
                           MACECalculator=Mock(name="MACECalculator"))
    monkeypatch.setitem(sys.modules, "mace.calculators", fake)
    return fake


def test_explicit_head_overrides_the_name_suffix(mace):
    from amorphgen.utils.calculators import MACE_FOUNDATION_MODELS, get_calculator

    get_calculator("mace-mh-1:omat_pbe", device="cpu", head="matpes_r2scan")
    kwargs = mace.mace_mp.call_args.kwargs
    assert (kwargs["model"], kwargs["head"]) == (MACE_FOUNDATION_MODELS["mace-mh-1"],
                                                 "matpes_r2scan")


def test_url_with_explicit_head_is_not_split(mace):
    from amorphgen.utils.calculators import _load_mace

    url = "https://example.org/models/custom.model"
    _load_mace(url, device="cpu", head="omat_pbe")
    mace.mace_mp.assert_called_once_with(model=url, device="cpu", head="omat_pbe")


# ── Buckingham Ewald: a cluster gets the guard's advice ─────────────────────

@pytest.mark.parametrize("pbc, cell", [(False, None), (True, None), (False, [10, 10, 10])],
                         ids=["no-cell", "pbc-no-cell", "cell-no-pbc"])
def test_ewald_on_a_cluster_points_to_wolf(pbc, cell):
    from amorphgen.utils.classical import BuckinghamCalculator

    atoms = Atoms("NaCl", positions=[(0, 0, 0), (2.8, 0, 0)], pbc=pbc, cell=cell)
    atoms.calc = BuckinghamCalculator({}, charges={"Na": 1, "Cl": -1}, cutoff=12.0)
    with pytest.raises(ValueError, match="coulomb_method='wolf'"):
        atoms.get_potential_energy()
