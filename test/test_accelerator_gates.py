"""Accelerator gates found in the 1.1.0 review: a failed first-use check keeps
refusing, MACE options are not dropped, checks are tied to the hardware path,
and a read-only or flock-less model store works. Stand-ins only: neither
Symmetrix package nor mace-torch is needed."""

import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes

import amorphgen.utils.accelerator as acc
import amorphgen.utils.calculators as calc_mod
from amorphgen.utils.accelerator import AcceleratorError, AcceleratorSettings


class _Fake(Calculator):
    """Forces 0.01 x positions, plus an offset (eV/A) to fail the check."""
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, offset=0.0):
        super().__init__()
        self.offset = offset

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = self.atoms.get_positions()
        self.results = {"energy": float(pos.sum()), "forces": pos * 0.01 + self.offset,
                        "stress": np.zeros(6)}


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "store"
    monkeypatch.setenv("AMORPHGEN_MODEL_STORE", str(path))
    monkeypatch.delenv("SYMMETRIX_BACKEND", raising=False)
    monkeypatch.setattr(calc_mod, "_load_mace", lambda *a, **k: _Fake())
    return path


@pytest.fixture
def stored_model(store):
    path = store / "symmetrix-xl-0.2.0" / "m__abc__1024.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    return path


# ── 1. A failed first-use check keeps refusing ──────────────────────────────

def test_a_failed_first_use_check_refuses_every_later_call(stored_model, monkeypatch):
    monkeypatch.setattr(acc, "resolve_flavour", lambda engine: ("symmetrix-xl", "0.2.0"))
    monkeypatch.setattr(acc, "prepare", lambda *a, **k: stored_model)
    monkeypatch.setattr(calc_mod, "_load_symmetrix", lambda *a, **k: _Fake(offset=0.01))
    calc = acc.load_accelerated(AcceleratorSettings.from_config("symmetrix-xl"),
                                model="mace-mpa-0", model_path=None, dtype="float64",
                                device="cpu")
    atoms = bulk("NaCl", "rocksalt", a=5.6)
    atoms.calc = calc
    for _ in range(3):                    # e.g. a warm-up that caught the first error
        with pytest.raises(AcceleratorError, match="differs from MACE"):
            atoms.get_potential_energy()
        atoms.rattle(0.01)
    assert "calculate" in vars(calc)


def test_turbomace_torchsim_validates_first_batch_before_evaluation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from amorphgen.utils import turbomace_backend

    class NativeModel(torch.nn.Module):
        tm = SimpleNamespace(device="cpu", precision="fp64")

        def forward(self, state):
            return state

    path = tmp_path / "m.tmace"
    monkeypatch.setattr(acc, "prepare", lambda *args, **kwargs: path)
    monkeypatch.setattr(acc, "resolve_flavour", lambda engine: ("turbomace", "0.1.0"))
    monkeypatch.setattr(turbomace_backend, "torchsim_model", lambda *args: NativeModel())
    check = Mock(side_effect=[AcceleratorError("reference differs"), None])
    monkeypatch.setattr(acc, "validate", check)
    model = acc.torchsim_model({"engine": "turbomace", "store": str(tmp_path)},
                               model="mace-mpa-0", model_path=None, dtype="float64",
                               device=torch.device("cpu"), torch_dtype=torch.float64)
    check.assert_not_called()
    state = SimpleNamespace(atomic_numbers=torch.tensor([14, 14, 8, 8]))
    with pytest.raises(AcceleratorError, match="reference differs"):
        model(state)
    assert model(state=state) is state
    assert model(state) is state
    assert check.call_count == 2
    for call in check.call_args_list:
        assert call.args == (path, model)
        assert call.kwargs["elements"] == ["O", "Si"] and call.kwargs["torchsim"]


# ── 2. MACE options are applied or refused, never dropped ───────────────────

@pytest.fixture
def routed(monkeypatch):
    calls = {}

    def load_accelerated(settings, **kwargs):
        calls["accelerated"] = kwargs
        return "accelerated"

    def load_mace(model, device, **kwargs):
        calls["mace"] = {"model": model, **kwargs}
        return "mace"

    monkeypatch.setattr(acc, "load_accelerated", load_accelerated)
    monkeypatch.setattr(calc_mod, "_load_mace", load_mace)
    return calls


@pytest.mark.parametrize("model, head, expected", [
    ("mace-mh-1", "omat_pbe", "mace-mh-1:omat_pbe"),
    ("mace-mh-1:matpes_r2scan", "omat_pbe", "mace-mh-1:omat_pbe"),     # head= wins
    ("mace-mh-1:omat_pbe", None, "mace-mh-1:omat_pbe"),
])
def test_the_head_reaches_the_accelerator(routed, model, head, expected):
    extra = {"head": head} if head else {}
    assert calc_mod.get_calculator(model, device="cpu", accelerator="symmetrix-xl",
                                   **extra) == "accelerated"
    assert routed["accelerated"]["model"] == expected


def test_a_named_accelerator_refuses_other_mace_options(routed):
    with pytest.raises(AcceleratorError, match="cannot apply the MACE option.*dispersion"):
        calc_mod.get_calculator("mace-mpa-0", device="cpu", accelerator="symmetrix-xl",
                                dispersion=True)
    assert "accelerated" not in routed


def test_auto_runs_plain_mace_with_other_mace_options(routed, capsys):
    assert calc_mod.get_calculator("mace-mpa-0", device="cpu", accelerator="auto",
                                   dispersion=True) == "mace"
    assert routed["mace"]["dispersion"] is True and "accelerated" not in routed
    assert "not accelerated; running plain MACE" in capsys.readouterr().out


# ── 3. A check covers only the hardware path it ran on ──────────────────────

def _check(stored_model, offset, **kwargs):
    return acc.validate(stored_model, _Fake(offset=offset), model="mace-mpa-0",
                        model_path=None, elements=["O"], dtype="float32",
                        tolerance=1.0, **kwargs)


def test_a_cpu_check_does_not_cover_the_gpu(stored_model):
    assert _check(stored_model, 0.0, device="cpu")["passed"]
    assert _check(stored_model, 0.0, device="cpu:0")["passed"]      # read back, same path
    with pytest.raises(AcceleratorError, match="differs from MACE"):
        _check(stored_model, 0.01, device="cuda")


def test_turbomace_torchsim_checks_its_own_predictions_after_ase_passes(store):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    path = store / "turbomace-0.1.0" / "m.tmace"
    path.parent.mkdir(parents=True)
    path.touch()
    assert _check(path, 0.0, device="cpu")["passed"]

    class WrongForces:
        dtype, device = torch.float32, torch.device("cpu")

        def forward(self, state):
            return {"energy": state.positions.sum().reshape(1),
                    "forces": state.positions * 0.01 + 0.02,
                    "stress": state.positions.new_zeros((1, 3, 3))}

    with pytest.raises(AcceleratorError, match="differs from MACE"):
        acc.validate(path, WrongForces(), model="mace-mpa-0", model_path=None,
                     elements=["O"], dtype="float32", device="cpu", tolerance=1.0, torchsim=True)


def test_another_symmetrix_backend_gets_its_own_check(stored_model, monkeypatch):
    assert _check(stored_model, 0.0, device="cuda")["passed"]
    monkeypatch.setenv("SYMMETRIX_BACKEND", "cpu")
    with pytest.raises(AcceleratorError, match="differs from MACE"):
        _check(stored_model, 0.01, device="cuda")


def test_another_symmetrix_package_version_gets_its_own_check(stored_model, monkeypatch):
    assert _check(stored_model, 0.0, device="cuda")["passed"]
    monkeypatch.setattr(acc, "_runtime", lambda device: {
        "device": device, "backend": None, "packages": {"symmetrix-xl-cuda12": "0.3.0"}})
    with pytest.raises(AcceleratorError, match="differs from MACE"):
        _check(stored_model, 0.01, device="cuda")


# ── 4. Read-only and flock-less stores ──────────────────────────────────────

@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "my_finetuned.model"
    path.write_bytes(b"fake mace weights v1")
    return path


@pytest.fixture
def converter(monkeypatch):
    def fake_run(command, capture_output, text):
        Path(command[command.index("--output") + 1]).write_text("{}")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)


def _read_only(path):
    for root, dirs, files in os.walk(path):
        os.chmod(root, stat.S_IRUSR | stat.S_IXUSR)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0,
                    reason="needs POSIX permissions that apply to this user")
def test_a_read_only_store_serves_a_converted_model_and_its_check(
        store, model_file, converter, capsys):
    target = acc.prepare(model_path=str(model_file), flavour="symmetrix-xl", version="0.2.0")
    _read_only(store)
    try:
        assert acc.prepare(model_path=str(model_file), flavour="symmetrix-xl",
                           version="0.2.0", convert=False) == target
        result = acc.validate(target, _Fake(), model="mace-mpa-0", model_path=None,
                              elements=["O"], dtype="float64", tolerance=1.0, device="cuda")
        assert result["passed"]
        assert "Could not record the check" in capsys.readouterr().out
    finally:
        for root, dirs, files in os.walk(store):
            os.chmod(root, stat.S_IRWXU)


def test_a_store_without_flock_still_converts(store, model_file, converter, monkeypatch):
    import fcntl

    def no_flock(handle, operation):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", no_flock)
    target = acc.prepare(model_path=str(model_file), flavour="symmetrix-xl", version="0.2.0")
    assert target.is_file()
    assert json.loads((store / "index.json").read_text())
