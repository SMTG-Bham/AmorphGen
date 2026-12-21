"""A foundation potential under a barostat at high temperature gives a warning."""
from argparse import Namespace

import pytest

from amorphgen.cli import _md_stages_for_mode, _warn_foundation_npt
from amorphgen.configs.default_config import DEFAULT_CONFIG
from amorphgen.utils import merge_config
from amorphgen.utils.calculators import (
    foundation_npt_stages,
    foundation_npt_warning,
    is_foundation_model,
)

ALL = [1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("model, path, expected", [
    ("mace-mpa-0", None, True),
    ("MACE-MPA-0", None, True),
    ("chgnet", None, True),
    ("7net-mf-ompa", None, True),
    ("mace-mpa-0", "my_model.model", False),
    ("buckingham", None, False),
    ("lammps", None, False),
    (None, None, False),
])
def test_is_foundation_model(model, path, expected):
    assert is_foundation_model(model, path) is expected


def test_default_config_is_flagged():
    found = foundation_npt_stages(DEFAULT_CONFIG, ALL)
    assert [(n, sec) for n, sec, _ in found] == [(3, "melt"), (4, "eq_high")]
    text = foundation_npt_warning(DEFAULT_CONFIG, ALL)
    assert "--melt-ensemble NVT" in text and "--eq-high-ensemble NVT" in text
    assert "mace-mpa-0" in text


def test_fixed_volume_is_silent():
    cfg = merge_config(DEFAULT_CONFIG, {"melt": {"ensemble": "NVT"},
                                        "eq_high": {"ensemble": "NVT"}})
    assert foundation_npt_warning(cfg, ALL) is None


def test_classical_and_user_models_are_silent():
    assert foundation_npt_warning(merge_config(DEFAULT_CONFIG, {"model": "buckingham"}), ALL) is None
    cfg = merge_config(DEFAULT_CONFIG, {"model_path": "trained.model"})
    assert foundation_npt_warning(cfg, ALL) is None


def test_low_temperature_npt_is_silent():
    cfg = merge_config(DEFAULT_CONFIG, {
        "melt": {"ensemble": "NVT"}, "eq_high": {"ensemble": "NVT"},
        "eq_low": {"ensemble": "NPT", "T": 300}})
    assert foundation_npt_warning(cfg, ALL) is None


def test_only_requested_stages_count():
    assert foundation_npt_warning(DEFAULT_CONFIG, [5, 6, 7]) is None
    assert [n for n, _, _ in foundation_npt_stages(DEFAULT_CONFIG, [4, 5, 6, 7])] == [4]


def _args(**kw):
    base = dict(analyse=False, random_gen=False, batch_opt=False, convert=None,
                rank_from_log=None, list_models=False, mq_ensemble=False,
                hybrid_ensemble=False, batch_quench=False, batch_stages=None,
                input_file=None, stages=None, model=None, model_path=None)
    base.update(kw)
    return Namespace(**base)


def test_stages_per_mode():
    assert _md_stages_for_mode(_args(input_file="POSCAR"), {}) == ALL
    assert _md_stages_for_mode(_args(mq_ensemble=True, input_file="POSCAR"), {}) == [2, 3, 4, 5, 6]
    assert _md_stages_for_mode(_args(hybrid_ensemble=True), {}) == [4, 5, 6]
    assert _md_stages_for_mode(_args(hybrid_ensemble=True), {"engine": "torchsim"}) == []
    assert _md_stages_for_mode(_args(analyse=True, input_file="structures"), {}) == []
    assert _md_stages_for_mode(_args(random_gen=True), {}) == []


def test_cli_warning_printed(capsys):
    _warn_foundation_npt(_args(input_file="POSCAR"), {})
    assert "run NPT with the foundation potential" in capsys.readouterr().out
    _warn_foundation_npt(_args(input_file="POSCAR"), {"model": "buckingham"})
    assert capsys.readouterr().out == ""
    _warn_foundation_npt(_args(input_file="POSCAR", model_path="trained.model"), {})
    assert capsys.readouterr().out == ""
    _warn_foundation_npt(_args(hybrid_ensemble=True), {"engine": "torchsim"})
    assert capsys.readouterr().out == ""
