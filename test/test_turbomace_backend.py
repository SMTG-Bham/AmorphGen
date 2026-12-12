"""TurboMACE model selection and CPU inference through the two public engines."""

import hashlib
import json
import sys
from copy import deepcopy
from importlib import resources
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator

from amorphgen.cli import _infer_potential_model
from amorphgen.configs.yaml_config import load_yaml_config
from amorphgen.utils import calculators
from amorphgen.utils.run_provenance import calculator_provenance


@pytest.fixture
def program(tmp_path):
    path = tmp_path / "model.tmace"
    path.write_bytes(b"test program")
    return path


def test_native_selection_and_fail_fast(tmp_path):
    assert calculators.backend_for("mace-mpa-0", "custom.TMACE") == "turbomace"
    assert calculators.backend_for("TurboMACE", "custom.tmace") == "turbomace"
    assert calculators.backend_for("mace-mpa-0", "custom.model") == "mace"
    with pytest.raises(ValueError, match=r"\.tmace"):
        calculators.backend_for("turbomace")
    with pytest.raises(FileNotFoundError, match="absent.tmace"):
        calculators.require_potential("turbomace", str(tmp_path / "absent.tmace"))


@pytest.mark.parametrize("selection", [{"model_path": "export.tmace"}, {"accelerator": "turbomace"}])
def test_metal_and_hip_device_preflight(selection):
    calculators.require_dtype("mace-mpa-0", "auto", device="mps", engine="ase", **selection)
    with pytest.raises(ValueError, match="float32"):
        calculators.require_dtype("mace-mpa-0", "float64", device="metal", engine="ase", **selection)
    for device in ("hip", "metal"):
        with pytest.raises(ValueError, match="torch-sim"):
            calculators.require_dtype("mace-mpa-0", "float32", device=device, engine="torchsim",
                                      **selection)


def test_yaml_and_cli_select_native_program(tmp_path):
    path = tmp_path / "calc.yaml"
    path.write_text("model_path: example.tmace\nturbomace_params:\n  head: pbe\n  skin: 0.8\n")
    options = load_yaml_config(str(path))
    assert _infer_potential_model(options) is None
    assert options["model"] == "turbomace"
    assert calculators.potential_kwargs(options) == {"turbomace_params": {"head": "pbe", "skin": 0.8}}
    assert "turbomace" in _infer_potential_model({"model": "chgnet", "model_path": "example.tmace"})
    path.write_text("turbomace_params:\n  skinn: 0.8\n")
    with pytest.raises(ValueError, match="skinn"):
        load_yaml_config(str(path))


def test_missing_turbomace_points_to_install_extra(program, monkeypatch):
    monkeypatch.setitem(sys.modules, "turbomace", None)
    monkeypatch.setitem(sys.modules, "turbomace.ase", None)
    with pytest.raises(calculators.BackendNotInstalledError, match=r"amorphgen\[turbomace\]"):
        calculators.get_calculator(model_path=program, device="cpu")
    with pytest.raises(ValueError, match="turbomace_params"):
        calculators.get_calculator("lj", device="cpu", turbomace_params={"skin": 1.0})


def test_float64_with_the_resolved_mac_device_runs_on_cpu(program, monkeypatch, capsys):
    """device="auto" reaches the loader as "mps" on a Mac; float64 then needs the CPU."""
    from amorphgen.utils import turbomace_backend

    class NativeCalculator(Calculator):
        def __init__(self, model, *, device, precision):
            super().__init__()
            self.settings = (device, precision)

    module = ModuleType("turbomace.ase")
    module.TurboMACECalculator = NativeCalculator
    monkeypatch.setitem(sys.modules, module.__name__, module)
    calc = calculators.get_calculator(model_path=str(program), device="mps", default_dtype="float64")
    assert calc.settings == ("cpu", "fp64")
    assert "running on cpu" in capsys.readouterr().out
    # float32 and the default precision stay on the Apple GPU
    for dtype in ("float32", "auto"):
        assert calculators.get_calculator(model_path=str(program), device="mps",
                                          default_dtype=dtype).settings == ("mps", "fp32")
    assert turbomace_backend.cpu_for_float64("cuda", "float64") == "cuda"
    # an explicit Metal device with float64 is still refused
    with pytest.raises(ValueError, match="float32"):
        calculators.get_calculator(model_path=str(program), device="metal", default_dtype="float64")


@pytest.mark.parametrize("device, dtype, precision", [
    ("cpu", "auto", "fp64"), ("cpu", "float32", "fp32"), ("metal", "auto", "fp32"),
])
def test_native_ase_precision_head_and_stage_copy(program, monkeypatch, device, dtype, precision):
    class NativeCalculator(Calculator):
        def __init__(self, model, *, device, precision, head, skin):
            super().__init__()
            self.settings = (str(model), device, precision, head, skin)
            self.model = SimpleNamespace(precision=precision, device=device)

        def __reduce_ex__(self, protocol):
            raise TypeError("native evaluator cannot be pickled")

    module = ModuleType("turbomace.ase")
    module.TurboMACECalculator = NativeCalculator
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg = {"model_path": str(program), "device": device, "default_dtype": dtype,
           "turbomace_params": {"head": "pbe", "skin": 0.8}}
    atoms = Atoms("H")
    atoms.calc = calculators.get_calculator(**cfg)
    assert isinstance(atoms.calc, NativeCalculator)
    assert atoms.calc.settings == (str(program), device, precision, "pbe", 0.8)
    assert deepcopy(atoms).calc is atoms.calc
    provenance = calculator_provenance(cfg, atoms.calc)
    assert provenance["model"]["name"] == "turbomace"
    assert provenance["model"]["sha256"] == hashlib.sha256(program.read_bytes()).hexdigest()
    assert provenance["model"]["options"] == cfg["turbomace_params"]
    assert provenance["precision"]["resolved"] == {"fp32": "float32", "fp64": "float64"}[precision]
    program.write_bytes(b"replacement weights")
    injected = calculator_provenance({}, atoms.calc, injected=True)
    assert injected["model"]["sha256"] == provenance["model"]["sha256"]
    assert injected["model"]["options"] == cfg["turbomace_params"]


def test_torchsim_uses_native_runtime_with_requested_options(program, monkeypatch):
    from amorphgen.utils import torchsim_engine

    torch = SimpleNamespace(float32="torch.float32", float64="torch.float64", device=str)
    native = Mock(return_value=SimpleNamespace(tm=SimpleNamespace(is_field=False)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "turbomace.torchsim", SimpleNamespace(TorchSimModel=native))
    monkeypatch.setattr(torchsim_engine, "_require", lambda: None)
    model = torchsim_engine.build_model("mace-mpa-0", model_path=str(program),
                                        device="cpu", dtype="float32",
                                        turbomace_params={"skin": 0.6})
    assert model is native.return_value
    args, options = native.call_args
    assert str(args[0] if args else options["model"]) == str(program)
    assert options["dtype"] is torch.float32
    assert (options["device"], options["precision"], options["skin"]) == ("cpu", "fp32", 0.6)


def test_batch_quench_forwards_native_program_options(program, tmp_path, monkeypatch, cu_bulk):
    from ase.io import write
    from amorphgen.pipeline.batch_quench import run_torchsim
    from amorphgen.utils import torchsim_engine, torchsim_md

    builder = Mock(return_value=object())
    monkeypatch.setattr(torchsim_engine, "build_model", builder)
    monkeypatch.setattr(torchsim_md, "batch_nvt", lambda atoms, *args, **kwargs: atoms)
    snapshot = tmp_path / "snapshot.xyz"
    write(snapshot, cu_bulk)
    options = {"head": "pbe", "skin": 0.4}
    run_torchsim([str(snapshot)], stages=[4], work_dir=str(tmp_path / "quench"), batch_size=1,
                 cfg_override={"model_path": str(program), "default_dtype": "float32",
                               "turbomace_params": options, "eq_high": {"ensemble": "NVT", "steps": 1}})
    assert builder.call_args.kwargs["model_path"] == str(program)
    assert builder.call_args.kwargs["dtype"] == "float32"
    assert builder.call_args.kwargs["turbomace_params"] == options


@pytest.fixture
def doctor_program():
    """Use the tiny model and independent mace-torch reference bundled upstream."""
    pytest.importorskip("turbomace.ase")
    doctor = pytest.importorskip("turbomace_doctor")
    data = resources.files(doctor).joinpath("data")
    if not data.joinpath("doctor.tmace").is_file() or not data.joinpath("doctor.json").is_file():
        pytest.skip("TurboMACE's smoke-test reference is unavailable in this installation")
    ref = json.loads(data.joinpath("doctor.json").read_text())
    atoms = Atoms(**{key: ref[key] for key in ("numbers", "positions", "pbc", "cell")})
    with resources.as_file(data.joinpath("doctor.tmace")) as path:
        yield str(path), atoms, ref


def test_cpu_ase_matches_mace_reference(doctor_program):
    path, atoms, ref = doctor_program
    atoms.calc = calculators.get_calculator(model_path=path, device="cpu")
    assert atoms.get_potential_energy() == pytest.approx(ref["energy"], abs=1e-6)
    np.testing.assert_allclose(atoms.get_forces(), ref["forces"], atol=1e-6)
    stress = atoms.get_stress()
    assert stress.shape == (6,) and np.isfinite(stress).all()
    assert deepcopy(atoms).calc is atoms.calc


def test_cpu_torchsim_batch_matches_reference(doctor_program):
    ts = pytest.importorskip("torch_sim")
    from amorphgen.utils.torchsim_engine import build_model

    path, atoms, ref = doctor_program
    model = build_model("turbomace", model_path=path, device="cpu", dtype="float64")
    atoms.calc = calculators.get_calculator(model_path=path, device="cpu")
    stress = atoms.get_stress(voigt=False)
    state = ts.initialize_state([atoms, atoms.copy()], model.device, model.dtype)
    batch = model(state)
    np.testing.assert_allclose(batch["energy"].detach().cpu(), [ref["energy"]] * 2, atol=1e-6)
    np.testing.assert_allclose(batch["forces"].detach().cpu(), np.tile(ref["forces"], (2, 1)),
                               atol=1e-6)
    np.testing.assert_allclose(batch["stress"].detach().cpu(), [stress, stress], atol=1e-7)


def test_torchsim_keeps_heads_and_physical_inputs_on_state_slices(doctor_program):
    """The native model reads these extras after systems finish or a new MD stage starts."""
    ts = pytest.importorskip("torch_sim")
    from amorphgen.utils.torchsim_engine import _TorchSafetyBridge, build_model

    path, atoms, _ = doctor_program
    model = build_model("turbomace", model_path=path, device="cpu")
    # The reference program ships with one head. Set the metadata used during
    # ASE-to-state conversion to exercise a multi-head embedding and polar inputs.
    model.tm.program.meta.update(head="a", program_heads=["a", "b"],
                                 embedding={"features": [{"name": "total_charge", "per": "graph"},
                                                         {"name": "weights", "per": "atom"}]})
    model.tm.is_polar = True
    a, b = atoms.copy(), atoms.copy()
    a.info.update(head="b", charge=-1, spin=3, external_field=[0.1, 0.2, 0.3])
    b.info.update(charge=4, total_charge=2)
    a.set_array("weights", np.arange(len(a))[:, None])
    b.set_array("weights", np.ones((len(b), 1)))
    guard = _TorchSafetyBridge([a, b])
    state = guard.attach(ts.initialize_state([a, b], model.device, model.dtype), model)
    order = state[[1, 0]].clone()
    assert model._features(order)["head"].tolist() == [0, 1]
    assert order.total_charge.tolist() == [2, -1]
    assert order.total_spin.tolist() == [1, 3]
    np.testing.assert_allclose(order.external_field.tolist(), [[0, 0, 0], [0.1, 0.2, 0.3]])
    frames = guard.atoms(order)
    np.testing.assert_array_equal(frames[0].arrays["weights"], b.arrays["weights"])
    np.testing.assert_array_equal(frames[1].arrays["weights"], a.arrays["weights"])
    assert frames[1].info["head"] == "b"


def test_torchsim_refuses_unhandled_macefield_input(program, monkeypatch):
    from amorphgen.utils.turbomace_backend import torchsim_model

    native = Mock(return_value=SimpleNamespace(tm=SimpleNamespace(is_field=True)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=str, float32="float32"))
    monkeypatch.setitem(sys.modules, "turbomace.torchsim", SimpleNamespace(TorchSimModel=native))
    with pytest.raises(ValueError, match="MACEField.*ASE"):
        torchsim_model(program, "cpu", "float32")
