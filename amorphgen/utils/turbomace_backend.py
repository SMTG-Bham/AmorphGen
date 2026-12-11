"""Load exported TurboMACE programs through their native ASE and torch-sim adapters."""

import os
from functools import partial


# Run options shared by the two adapters. Device and precision belong to
# AmorphGen's top-level device/default_dtype settings.
OPTION_TYPES = {
    "head": (str, int),
    "skin": (str, int, float),
    "radial": str,
    "spline_tol": (int, float),
    "spline_mem_budget": int,
    "neighbor_backend": str,
    "elements": list,
    "num_threads": int,
    "dispersion": dict,
}

_PRECISION = {"float32": "fp32", "float64": "fp64"}


def is_turbomace_file(path):
    return path is not None and os.fspath(path).lower().endswith(".tmace")


def require_program(path):
    if not is_turbomace_file(path):
        raise ValueError("TurboMACE needs an exported program: --model-path model.tmace. "
                         "For a MACE checkpoint use --accelerator turbomace.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"TurboMACE model file not found: {path}")


def resolve_dtype(device, default_dtype):
    metal = str(device) in ("mps", "metal")
    if default_dtype in (None, "auto"):
        return "float32" if metal else "float64"
    if default_dtype not in _PRECISION:
        raise ValueError(f"TurboMACE requires float32 or float64, got {default_dtype!r}")
    if metal and default_dtype != "float32":
        raise ValueError("TurboMACE on Apple Metal requires float32; use --dtype float32 or auto.")
    return default_dtype


def cpu_for_float64(device, default_dtype):
    """The device for a run that asks for float64, which Apple GPUs do not have.

    ``device="auto"`` reaches the loader already resolved to ``"mps"`` on a
    Mac, so it cannot be told from an explicit choice here. Run on the CPU,
    as plain MACE does there; the command line has by then refused an
    explicit ``--device mps`` with float64 (``require_dtype``).
    """
    if str(device) == "mps" and default_dtype == "float64":
        print("[TurboMACE] float64 is not available on the Apple GPU; running on cpu "
              "(--dtype float32 uses the GPU)")
        return "cpu"
    return device


def _options(options):
    kwargs = dict(options or {})
    if isinstance(kwargs.get("dispersion"), dict):
        from turbomace import Dispersion
        kwargs["dispersion"] = Dispersion(**kwargs["dispersion"])
    return kwargs


def ase_calculator(path, device, default_dtype, options=None):
    from .calculators import BackendNotInstalledError, shareable_calculator
    from .persistence import sha256_file

    require_program(path)
    dtype = resolve_dtype(device, default_dtype)
    try:
        from turbomace.ase import TurboMACECalculator
    except ImportError as exc:
        raise BackendNotInstalledError(
            'TurboMACE could not be loaded. Install it with pip install "amorphgen[turbomace]". '
            f'Import error: {exc}') from exc

    calc = shareable_calculator(TurboMACECalculator)(
        os.fspath(path), device=device, precision=_PRECISION[dtype],
        **_options(options))
    # Batch workflows can receive this calculator already constructed. Keep
    # the loaded program's identity even if its source is subsequently replaced.
    calc.amorphgen_program = {
        "path": os.path.abspath(path), "sha256": sha256_file(path),
        "precision": dtype, "options": {k: v for k, v in (options or {}).items() if k in OPTION_TYPES},
    }
    return calc


def torchsim_model(path, device, dtype, options=None):
    import torch
    from .calculators import BackendNotInstalledError

    require_program(path)
    try:
        from turbomace.torchsim import TorchSimModel
    except ImportError as exc:
        raise BackendNotInstalledError(
            'TurboMACE with torch-sim needs pip install "amorphgen[turbomace,torchsim]". '
            f'Import error: {exc}') from exc

    dtype = resolve_dtype(device, dtype)
    model = TorchSimModel(
        os.fspath(path), device=torch.device(device), dtype=getattr(torch, dtype),
        precision=_PRECISION[dtype], **_options(options))
    if model.tm.is_field:
        raise ValueError("TurboMACE's torch-sim adapter does not forward the required cell and "
                         "electric-field inputs for MACEField models. Use the ASE engine.")
    # Most of the CUDA workspace belongs to the C++ engine. Include those
    # allocations when choosing how many structures to run together.
    model.amorphgen_native_cuda_memory = True
    model.amorphgen_attach_inputs = partial(_attach_inputs, model.tm)
    return model


def _attach_inputs(native, state, atoms_list):
    """Store the same ASE inputs the native calculator reads in sliceable state extras."""
    import numpy as np
    import torch
    from turbomace.embedding import features_from_atoms, per_atom_names
    from turbomace.polar import system_inputs

    # Includes the index of each structure's head, with the program's default
    # for an unspecified head, and the canonical embedding features.
    features = features_from_atoms(native.program, atoms_list)
    atom_names = per_atom_names(native.program)
    fields = system_inputs(atoms_list, native.dispersion, native.is_polar)
    for input_name, state_name in (("total_charges", "total_charge"), ("total_spins", "total_spin"),
                                   ("external_fields", "external_field")):
        value = fields.get(input_name)
        if value is None:
            continue
        if state_name in features:
            # The native adapter reads one state attribute for both channels.
            # E.g. a fixed D4 charge can differ from an embedding's default.
            if state_name in atom_names or not np.array_equal(features[state_name].ravel(), value.ravel()):
                raise ValueError(f"TurboMACE's torch-sim adapter requires matching {state_name} "
                                 "for its embedding and electrostatics. Use the ASE engine.")
        else:
            features[state_name] = value
    for name, value in features.items():
        extras = state.atom_extras if name in atom_names else state.system_extras
        extras[name] = torch.as_tensor(value, device=state.device)
    return atom_names
