"""Consecutive MD stages that do not meet at one temperature give a warning."""
from argparse import Namespace

import pytest

from amorphgen.cli import _warn_stage_temperatures
from amorphgen.configs.default_config import DEFAULT_CONFIG
from amorphgen.utils import merge_config
from amorphgen.utils.common import stage_temperature_jumps, stage_temperature_warning

ALL = [1, 2, 3, 4, 5, 6, 7]


def test_the_default_stages_join_up():
    assert stage_temperature_jumps(DEFAULT_CONFIG, ALL) == []
    assert stage_temperature_warning(DEFAULT_CONFIG, ALL) is None


def test_every_boundary_is_checked():
    cfg = merge_config(DEFAULT_CONFIG, {
        "eq_premelt": {"T": 400}, "melt": {"T_start": 300, "T_end": 2500},
        "eq_high": {"T": 3000}, "quench": {"T_start": 2000, "T_end": 300},
        "eq_low": {"T": 500}})
    assert stage_temperature_jumps(cfg, ALL) == [
        (2, "eq_premelt.T", 400.0, 3, "melt.T_start", 300.0),
        (3, "melt.T_end", 2500.0, 4, "eq_high.T", 3000.0),
        (4, "eq_high.T", 3000.0, 5, "quench.T_start", 2000.0),
        (5, "quench.T_end", 300.0, 6, "eq_low.T", 500.0),
    ]
    text = stage_temperature_warning(cfg, ALL)
    assert "stage 4 ends at 3000 K (eq_high.T), stage 5 starts at 2000 K (quench.T_start)" in text


def test_only_the_stages_that_run_are_compared():
    cfg = merge_config(DEFAULT_CONFIG, {"melt": {"T_end": 2500}})
    assert stage_temperature_jumps(cfg, [5, 6, 7]) == []        # stage 3 does not run
    assert len(stage_temperature_jumps(cfg, [3, 4])) == 1
    # a skipped stage: the neighbours that do run are compared with each other
    cfg = merge_config(DEFAULT_CONFIG, {"eq_high": {"T": 2000}})
    assert stage_temperature_jumps(cfg, [4, 6]) == [
        (4, "eq_high.T", 2000.0, 6, "eq_low.T", 300.0)]
    assert stage_temperature_jumps(cfg, [1, 7]) == []


def test_a_difference_within_the_tolerance_is_not_reported():
    cfg = merge_config(DEFAULT_CONFIG, {"eq_high": {"T": 3000.5}})
    assert stage_temperature_jumps(cfg, ALL) == []


def test_a_temperature_that_is_not_a_number_is_skipped():
    cfg = merge_config(DEFAULT_CONFIG, {"eq_high": {"T": None}})
    assert stage_temperature_jumps(cfg, [3, 4, 5]) == []


@pytest.mark.parametrize("mode, expected", [
    (dict(input_file="in.xyz"), True),
    (dict(mq_ensemble=True), True),
    (dict(hybrid_ensemble=True), True),
    (dict(batch_quench=True), False),          # stages 5-7: the hold does not run
    (dict(random_gen=True), False),
    (dict(analyse=True), False),
])
def test_the_cli_warns_in_the_modes_that_run_the_stages(capsys, mode, expected):
    override = {"eq_high": {"T": 2000}}          # quench still starts at 3000 K
    _warn_stage_temperatures(Namespace(**mode), override)
    out = capsys.readouterr().out
    assert ("temperature jumps" in out) is expected


def test_hybrid_with_torchsim_is_checked_too(capsys):
    _warn_stage_temperatures(Namespace(hybrid_ensemble=True),
                             {"engine": "torchsim", "eq_high": {"T": 2000}})
    assert "stage 4 ends at 2000 K" in capsys.readouterr().out


def test_no_message_when_the_stages_join_up(capsys):
    _warn_stage_temperatures(Namespace(input_file="in.xyz"), {})
    assert capsys.readouterr().out == ""
