"""torch-sim stage 7 inherits the opt block under a partial final_opt (#90)."""

from unittest.mock import patch

import pytest
from ase.build import bulk
from ase.io import write

from amorphgen.pipeline.batch_quench import run_torchsim


class _Captured(Exception):
    pass


def _stage7_arguments(tmp_path, cfg_override):
    source = tmp_path / "input.xyz"
    write(source, bulk("Cu", cubic=True))
    observed = {}

    def capture(atoms, model, **kwargs):
        observed.update(kwargs)
        raise _Captured()

    with patch("amorphgen.utils.torchsim_engine.build_model", return_value=object()), \
         patch("amorphgen.utils.torchsim_engine.batch_relax", side_effect=capture):
        with pytest.raises(_Captured):
            run_torchsim([str(source)], stages=[7], batch_size=1,
                         work_dir=str(tmp_path / "run"), cfg_override=cfg_override)
    return {k: observed[k] for k in ("fmax", "max_steps", "optimizer", "cell_filter")}


OPT = {"fmax": 0.123, "max_steps": 2, "optimizer": "FIRE", "cell_filter": "none"}


def test_partial_final_opt_keeps_the_inherited_opt_settings(tmp_path):
    got = _stage7_arguments(tmp_path, {"opt": OPT, "final_opt": {"fmax": 0.234}})
    assert got == {"fmax": 0.234, "max_steps": 2, "optimizer": "FIRE", "cell_filter": "none"}


def test_explicit_final_opt_values_win(tmp_path):
    final = {"fmax": 0.3, "max_steps": 7, "optimizer": "BFGS", "cell_filter": "cubic"}
    assert _stage7_arguments(tmp_path, {"opt": OPT, "final_opt": final}) == final


def test_without_final_opt_the_opt_block_applies(tmp_path):
    assert _stage7_arguments(tmp_path, {"opt": OPT}) == OPT
