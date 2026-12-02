"""Batch resume checks each run's input, settings and model first (#88)."""

import os
from unittest.mock import patch

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones
from ase.io import read, write

from amorphgen.pipeline import batch_quench

CFG = {"opt": {"cell_filter": "none", "max_steps": 1}, "seed": 1}


def _ase(tmp_path, sources, cfg=CFG, calc=None, resume=False):
    return batch_quench.run([str(s) for s in sources], stages=[7], cfg_override=cfg,
                            work_dir=str(tmp_path / "run"), calc=calc or EMT(), resume=resume)


def test_a_changed_input_is_refused(tmp_path):
    source = tmp_path / "snapshot_0000.xyz"
    write(source, bulk("Cu", cubic=True))
    _ase(tmp_path, [source])
    write(source, bulk("Ag", cubic=True))
    with pytest.raises(ValueError, match="cannot resume: input_sha256 changed"):
        _ase(tmp_path, [source], resume=True)


def test_an_unchanged_run_resumes(tmp_path, capsys):
    source = tmp_path / "snapshot_0000.xyz"
    write(source, bulk("Cu", cubic=True))
    _ase(tmp_path, [source])
    resumed = _ase(tmp_path, [source], resume=True)
    assert "Already complete" in capsys.readouterr().out
    assert resumed[0].get_chemical_formula() == "Cu4"


def test_changed_settings_are_named(tmp_path):
    source = tmp_path / "snapshot_0000.xyz"
    write(source, bulk("Cu", cubic=True))
    _ase(tmp_path, [source])
    changed = {**CFG, "opt": {**CFG["opt"], "fmax": 0.2}}
    with pytest.raises(ValueError, match=r"settings\.final_opt\.fmax changed"):
        _ase(tmp_path, [source], cfg=changed, resume=True)


def test_a_different_calculator_is_refused(tmp_path):
    source = tmp_path / "snapshot_0000.xyz"
    write(source, bulk("Cu", cubic=True))
    _ase(tmp_path, [source])
    with pytest.raises(ValueError, match=r"model\.calculator changed"):
        _ase(tmp_path, [source], calc=LennardJones(), resume=True)


def test_a_changed_selection_is_refused(tmp_path):
    # without snapshot numbers, run_NNNN follows the position in the list
    sources = []
    for name, symbol in (("a", "Cu"), ("b", "Ag"), ("c", "Au")):
        sources.append(tmp_path / f"{name}.xyz")
        write(sources[-1], bulk(symbol, cubic=True))
    _ase(tmp_path, sources)
    with pytest.raises(ValueError, match=r"\[run_0000\] cannot resume: input_sha256"):
        _ase(tmp_path, sources[1:], resume=True)


def test_a_mismatch_stops_before_any_run(tmp_path):
    sources = []
    for k in range(2):
        sources.append(tmp_path / f"snapshot_{k:04d}.xyz")
        write(sources[-1], bulk("Cu", cubic=True))
    _ase(tmp_path, sources)
    os.remove(tmp_path / "run" / "run_0000" / "final_amorphous.xyz")
    write(sources[1], bulk("Ag", cubic=True))
    with pytest.raises(ValueError, match=r"\[run_0001\]"):
        _ase(tmp_path, sources, resume=True)
    assert not (tmp_path / "run" / "run_0000" / "final_amorphous.xyz").exists()


def test_a_run_without_a_record_resumes_with_a_warning(tmp_path):
    source = tmp_path / "snapshot_0000.xyz"
    write(source, bulk("Cu", cubic=True))
    _ase(tmp_path, [source])
    os.remove(tmp_path / "run" / batch_quench._RESUME_RECORD)        # a v1.0.0 run
    with pytest.warns(UserWarning, match="has no batch_resume.json"):
        resumed = _ase(tmp_path, [source], resume=True)
    assert resumed[0].get_chemical_formula() == "Cu4"


def test_a_fresh_run_without_resume_rewrites_the_record(tmp_path):
    source = tmp_path / "snapshot_0000.xyz"
    write(source, bulk("Cu", cubic=True))
    _ase(tmp_path, [source])
    write(source, bulk("Ag", cubic=True))
    assert _ase(tmp_path, [source])[0].get_chemical_formula() == "Ag4"
    assert _ase(tmp_path, [source], resume=True)[0].get_chemical_formula() == "Ag4"


# ── torch-sim engine (stand-in model and integrator) ────────────────────────

TS_CFG = {"seed": 2026, "eq_high": {"ensemble": "NVT", "steps": 2, "T": 300, "timestep": 0.5}}


def _torchsim(tmp_path, sources, cfg=TS_CFG, resume=False):
    build = patch("amorphgen.utils.torchsim_engine.build_model", return_value=object())
    nvt = patch("amorphgen.utils.torchsim_md.batch_nvt",
                side_effect=lambda atoms, *args, **kwargs: atoms)
    with build as model, nvt:
        finals = batch_quench.run_torchsim([str(s) for s in sources], stages=[4],
                                           work_dir=str(tmp_path / "w"), cfg_override=cfg,
                                           batch_size=2, resume=resume)
    return finals, model


def _sources(tmp_path):
    sources = []
    for k in range(2):
        sources.append(tmp_path / f"snapshot_{k:04d}.xyz")
        write(sources[-1], bulk("Cu", cubic=True))
    return sources


def test_torchsim_refuses_a_changed_input_before_building_the_model(tmp_path):
    sources = _sources(tmp_path)
    _torchsim(tmp_path, sources)
    write(sources[1], bulk("Ag", cubic=True))
    build = patch("amorphgen.utils.torchsim_engine.build_model")
    with build as model, pytest.raises(ValueError, match=r"\[run_0001\] cannot resume: input_sha256"):
        batch_quench.run_torchsim([str(s) for s in sources], stages=[4],
                                  work_dir=str(tmp_path / "w"), cfg_override=TS_CFG,
                                  batch_size=2, resume=True)
    model.assert_not_called()


def test_torchsim_refuses_changed_stage_settings(tmp_path):
    sources = _sources(tmp_path)
    _torchsim(tmp_path, sources)
    hotter = {**TS_CFG, "eq_high": {**TS_CFG["eq_high"], "T": 400}}
    with pytest.raises(ValueError, match=r"settings\.eq_high\.T changed"):
        _torchsim(tmp_path, sources, cfg=hotter, resume=True)


def test_torchsim_resumes_an_unchanged_or_unrecorded_run(tmp_path):
    sources = _sources(tmp_path)
    fresh, _ = _torchsim(tmp_path, sources)
    assert sorted(_torchsim(tmp_path, sources, resume=True)[0]) == sorted(fresh)
    os.remove(tmp_path / "w" / "run_0000" / batch_quench._RESUME_RECORD)
    with pytest.warns(UserWarning, match=r"\[run_0000\] has no batch_resume.json"):
        _torchsim(tmp_path, sources, resume=True)
    assert read(fresh[0]).get_chemical_formula() == "Cu4"
