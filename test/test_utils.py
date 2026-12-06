"""
tests/test_utils.py
-------------------
Tier 1 unit tests for amorphgen.utils (no calculator needed).
"""

import sys
from types import SimpleNamespace

import pytest
import numpy as np
from ase import Atoms
from ase.build import bulk

from amorphgen.utils.common import (
    make_cubic, resolve_ramp, merge_config,
    TrajectoryWriter, TRAJ_FORMATS,
    resolve_device,
)
from amorphgen.utils.calculators import (
    _detect_backend, MACE_FOUNDATION_MODELS, MODEL_DESCRIPTIONS,
)
from amorphgen.configs import DEFAULT_CONFIG


class TestResolveDevice:
    """resolve_device: 'auto' resolution and the torch-free fallback."""

    @pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1", "mps"])
    def test_explicit_device_passes_through(self, monkeypatch, device):
        monkeypatch.setitem(sys.modules, "torch", None)
        assert resolve_device(device) == device

    @pytest.mark.parametrize("cuda, mps, expected", [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
        (False, None, "cpu"),  # Older torch builds may have no MPS backend.
    ])
    def test_auto_resolves_in_priority_order(self, monkeypatch, cuda, mps, expected):
        backends = SimpleNamespace()
        if mps is not None:
            backends.mps = SimpleNamespace(is_available=lambda: mps)
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends,
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
        assert resolve_device("auto") == expected

    def test_auto_without_torch_falls_back_to_cpu(self, monkeypatch):
        """The torch-free install contract: auto -> cpu, no ImportError."""
        import builtins
        real_import = builtins.__import__

        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise ImportError("torch not installed (simulated)")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_torch)
        assert resolve_device("auto") == "cpu"


# ═════════════════════════════════════════════════════════════════════════════
# Config
# ═════════════════════════════════════════════════════════════════════════════

class TestConfig:

    def test_default_config_has_required_keys(self):
        for key in ["model", "device", "opt", "melt", "eq_high", "quench", "eq_low"]:
            assert key in DEFAULT_CONFIG, f"Missing key: {key}"

    def test_default_model_is_mace(self):
        assert DEFAULT_CONFIG["model"] == "mace-mpa-0"

    def test_merge_config_basic(self):
        base = {"a": 1, "b": {"c": 2, "d": 3}}
        result = merge_config(base, {"b": {"c": 99}})
        assert result["a"] == 1
        assert result["b"]["c"] == 99
        assert result["b"]["d"] == 3  # preserved

    def test_merge_config_none_override(self):
        base = {"a": 1}
        result = merge_config(base, None)
        assert result == base

    def test_merge_config_does_not_mutate_original(self):
        base = {"a": {"b": 1}}
        result = merge_config(base, {"a": {"b": 2}})
        assert base["a"]["b"] == 1  # original unchanged
        assert result["a"]["b"] == 2


# ═════════════════════════════════════════════════════════════════════════════
# Temperature ramp
# ═════════════════════════════════════════════════════════════════════════════

class TestResolveRamp:

    def test_heating_ramp(self):
        temps = resolve_ramp(300, 3000, 100)
        assert temps[0] == 400          # T_start itself is not a segment
        assert temps[-1] == 3000
        assert len(temps) == 27         # 2700 K / 100 K -> exact rate
        assert all(temps[i] < temps[i+1] for i in range(len(temps)-1))

    def test_cooling_ramp(self):
        temps = resolve_ramp(3000, 300, -100)
        assert temps[0] == 2900
        assert temps[-1] == 300
        assert all(temps[i] > temps[i+1] for i in range(len(temps)-1))

    def test_single_step(self):
        temps = resolve_ramp(300, 300, 100)
        assert temps == [300]

    def test_zero_step_raises(self):
        with pytest.raises(ValueError):
            resolve_ramp(300, 3000, 0)

    def test_endpoint_always_included(self):
        temps = resolve_ramp(300, 2950, 100)
        assert 2950 in temps

    def test_non_divisible_span_never_overshoots(self):
        # 300 -> 3000 in steps of 700 is not divisible; the old range()-based
        # melt ramp emitted 3100 (past the endpoint).
        temps = resolve_ramp(300, 3000, 700)
        assert max(temps) == 3000
        assert temps[-1] == 3000

    def test_float_step_supported(self):
        # range() would raise TypeError on a float step.
        temps = resolve_ramp(300, 1000, 250.5)
        assert temps[0] == 550.5 and temps[-1] == 1000
        assert all(t2 > t1 for t1, t2 in zip(temps, temps[1:]))

    def test_mis_signed_step_does_not_hang_or_crash(self):
        # A positive step for a cooling ramp used to give an empty list
        # (IndexError) or, in the quench while-loop, an infinite loop.
        # Direction is now inferred from the endpoints.
        temps = resolve_ramp(3000, 300, +100)   # cooling, wrong sign
        assert temps[0] == 2900 and temps[-1] == 300
        assert all(t2 < t1 for t1, t2 in zip(temps, temps[1:]))


# ═════════════════════════════════════════════════════════════════════════════
# Cell helpers
# ═════════════════════════════════════════════════════════════════════════════

class TestMakeCubic:

    @pytest.mark.parametrize("cell", [
        [[4, 0, 0], [0, 5, 0], [0, 0, 6]],
        [[4, 0, 0], [1, 5, 0], [0.5, 1, 6]],
    ], ids=["orthorhombic", "skewed"])
    def test_reshapes_cell_preserving_volume_and_fractional_positions(self, cell):
        scaled = [[0.1, 0.2, 0.3], [0.8, 0.7, 0.6]]
        atoms = Atoms("Cu2", scaled_positions=scaled, cell=cell, pbc=True)
        volume = atoms.get_volume()

        result = make_cubic(atoms)

        assert len(result) == 2
        assert result.get_volume() == pytest.approx(volume)
        np.testing.assert_allclose(result.cell, np.eye(3) * volume ** (1 / 3))
        np.testing.assert_allclose(result.get_scaled_positions(), scaled)


# ═════════════════════════════════════════════════════════════════════════════
# Trajectory writer
# ═════════════════════════════════════════════════════════════════════════════

class TestTrajectoryWriter:

    def test_supported_formats(self):
        assert "extxyz" in TRAJ_FORMATS
        assert "xyz" not in TRAJ_FORMATS            # alias of extxyz, see _TRAJ_ALIASES
        from amorphgen.utils.common import _TRAJ_ALIASES
        assert _TRAJ_ALIASES["xyz"] == "extxyz"
        assert "traj" in TRAJ_FORMATS

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError):
            TrajectoryWriter("test.xyz", fmt="invalid_format")


# ═════════════════════════════════════════════════════════════════════════════
# Snapshot extraction (with burn-in)
# ═════════════════════════════════════════════════════════════════════════════

class TestExtractSnapshots:
    """Verify burn_in_frames option of extract_snapshots."""

    @staticmethod
    def _write_dummy_traj(path, n_frames):
        """Write a fake extxyz trajectory of n_frames Cu fcc cells."""
        from ase.io import write
        atoms_list = [bulk("Cu", "fcc", a=3.6 + 0.001 * i, cubic=True) * (2, 2, 2)
                      for i in range(n_frames)]
        write(path, atoms_list, format="extxyz")

    def test_no_burn_in_default(self, tmp_path):
        from amorphgen.utils.common import extract_snapshots
        traj = str(tmp_path / "traj.xyz")
        self._write_dummy_traj(traj, n_frames=20)
        out = str(tmp_path / "snaps")
        paths = extract_snapshots(traj, n_snapshots=5, output_dir=out)
        assert len(paths) == 5
        # First snapshot starts at frame 0
        assert "frame00000" in paths[0]

    def test_burn_in_skips_leading_frames(self, tmp_path):
        from amorphgen.utils.common import extract_snapshots
        traj = str(tmp_path / "traj.xyz")
        self._write_dummy_traj(traj, n_frames=20)
        out = str(tmp_path / "snaps")
        paths = extract_snapshots(traj, n_snapshots=5,
                                  burn_in_frames=10, output_dir=out)
        assert len(paths) == 5
        # First sampled index is the burn-in cutoff (10), not 0
        assert "frame00010" in paths[0]
        # Last sampled index is the final trajectory frame (n_frames - 1)
        assert "frame00019" in paths[-1]

    def test_burn_in_equal_to_length_raises(self, tmp_path):
        from amorphgen.utils.common import extract_snapshots
        traj = str(tmp_path / "traj.xyz")
        self._write_dummy_traj(traj, n_frames=10)
        with pytest.raises(ValueError):
            extract_snapshots(traj, n_snapshots=2, burn_in_frames=10,
                              output_dir=str(tmp_path / "snaps"))


# ═════════════════════════════════════════════════════════════════════════════
# Backend detection
# ═════════════════════════════════════════════════════════════════════════════

class TestBackendDetection:

    def test_mace_models_detected(self):
        for name in ["mace-mpa-0", "mace-mp-0b3-medium", "mace-mh-1",
                      "mace-omat-0", "mace-matpes-pbe"]:
            assert _detect_backend(name) == "mace"

    def test_chgnet_detected(self):
        assert _detect_backend("chgnet") == "chgnet"

    def test_sevennet_detected(self):
        assert _detect_backend("sevennet") == "sevennet"
        assert _detect_backend("7net-mf-ompa") == "sevennet"
        assert _detect_backend("7net-l3i5") == "sevennet"
        assert _detect_backend("7net-omat") == "sevennet"

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unrecognised model"):
            _detect_backend("nonexistent-model-xyz")

    def test_case_insensitive(self):
        assert _detect_backend("MACE-MPA-0") == "mace"
        assert _detect_backend("CHGNet") == "chgnet"
        assert _detect_backend("SevenNet") == "sevennet"


# ═════════════════════════════════════════════════════════════════════════════
# Model registry
# ═════════════════════════════════════════════════════════════════════════════

class TestModelRegistry:

    def test_mace_models_have_descriptions(self):
        # Short aliases intentionally share a checkpoint with a described
        # canonical name. Every distinct model must still be documented.
        described_checkpoints = {
            checkpoint for name, checkpoint in MACE_FOUNDATION_MODELS.items()
            if name in MODEL_DESCRIPTIONS and len(MODEL_DESCRIPTIONS[name]) > 10
        }
        assert described_checkpoints == set(MACE_FOUNDATION_MODELS.values())

    def test_descriptions_cover_all_backends(self):
        backends = {d.split()[0] for d in MODEL_DESCRIPTIONS.values()}
        assert "MACE-MPA-0" in backends or any("MACE" in b for b in backends)
        assert any("CHGNet" in b for b in backends)
        assert any("SevenNet" in b for b in backends)

    def test_mace_short_names_exist_upstream(self):
        # mace_mp takes any other name for a local file, so a name missing
        # upstream fails only when someone loads it. Names as of mace-torch 0.3.17.
        upstream = {
            "small", "medium", "large", "small-0b", "medium-0b", "small-0b2",
            "medium-0b2", "large-0b2", "medium-0b3", "medium-mpa-0", "small-omat-0",
            "medium-omat-0", "mace-matpes-pbe-0", "mace-matpes-r2scan-0", "mh-0", "mh-1",
        }
        short_names = {target for target in MACE_FOUNDATION_MODELS.values()
                       if not target.startswith("https://")}
        assert short_names <= upstream

    def test_default_model_in_registry(self):
        assert "mace-mpa-0" in MACE_FOUNDATION_MODELS


class TestResumeHelpers:
    """Shared frame-resume helpers (single home for the resume invariants)."""

    def test_ramp_resume_position(self):
        from amorphgen.utils.common import ramp_resume_position
        assert ramp_resume_position(0, 60, 4) == (0, 0)       # fresh
        assert ramp_resume_position(100, 60, 4) == (1, 40)    # mid-segment
        assert ramp_resume_position(120, 60, 4) == (2, 0)     # on boundary
        assert ramp_resume_position(240, 60, 4) == (4, 0)     # complete
        assert ramp_resume_position(999, 60, 4) == (4, 0)     # clamped

    def test_needs_velocity_init(self):
        import numpy as np
        from ase.build import bulk
        from amorphgen.utils.common import needs_velocity_init
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
        assert needs_velocity_init(atoms, 0)              # fresh run
        assert needs_velocity_init(atoms, 100)            # resumed, no momenta
        atoms.set_momenta(np.ones((len(atoms), 3)))
        assert not needs_velocity_init(atoms, 100)        # resumed w/ momenta

    def test_traj_log_interval_shared(self):
        """attach_outputs and read_md_checkpoint must share ONE interval."""
        import inspect
        from amorphgen.utils.common import (attach_outputs, read_md_checkpoint,
                                            TRAJ_LOG_INTERVAL)
        assert (inspect.signature(attach_outputs).parameters["interval"].default
                == TRAJ_LOG_INTERVAL)
        assert (inspect.signature(read_md_checkpoint).parameters["interval"].default
                == TRAJ_LOG_INTERVAL)


class TestRampTemperatureAllIntegrators:
    """Heating/cooling ramps must be able to change T for every npt_method (Tier 2, EMT)."""

    @pytest.mark.parametrize("method", ["berendsen", "mtk", "parrinello-rahman"])
    def test_set_md_temperature_and_logging_hook_across_segments(self, method, tmp_path):
        from ase.build import bulk
        from ase.calculators.emt import EMT
        from ase.io import read
        from amorphgen.utils.common import (build_md_dynamics, set_md_temperature, attach_outputs,
                                            thermalize_momenta)
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)); atoms.calc = EMT()
        thermalize_momenta(atoms, temperature_K=300, rng=np.random.default_rng(0))  # Berendsen divides by T
        dyn = build_md_dynamics(atoms, ensemble="NPT", T=300.0, timestep=1.0, npt_method=method)
        logger, traj = attach_outputs(dyn, atoms, str(tmp_path / "s.log"),
                                      str(tmp_path / "s_traj.xyz"), interval=2)
        dyn.run(4)
        set_md_temperature(dyn, 400.0)          # IsotropicMTKNPT has no set_temperature
        dyn.run(4)                              # NPT (PR) refuses if the atoms were wrapped in between
        logger.close(); traj.close()
        frames = read(str(tmp_path / "s_traj.xyz"), index=":")
        assert len(frames) >= 4
        assert frames[-1].calc is not None      # energy carried into the wrapped copy


class TestNoDeprecatedAseMdCalls:
    """The MD helpers avoid the ASE APIs deprecated in 3.28 (Langevin fixcm) and
    3.29 (MaxwellBoltzmannDistribution), and still work on the ASE floor (Tier 2)."""

    def test_nvt_langevin_leaves_the_centre_of_mass_free(self):
        import warnings
        from ase.calculators.emt import EMT
        from amorphgen.utils.common import build_md_dynamics
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)); atoms.calc = EMT()
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*fixcm")
            dyn = build_md_dynamics(atoms, ensemble="NVT", T=300.0,
                                    rng=np.random.default_rng(0))
        assert dyn.fix_com is False
        assert not atoms.constraints    # no FixCom: IsotropicMTKNPT refuses constrained atoms
        dyn.run(5)
        assert np.isfinite(atoms.get_potential_energy())

    def test_thermalize_momenta_is_seeded(self):
        import warnings
        from amorphgen.utils.common import thermalize_momenta
        a, b = (bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3)) for _ in range(2))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Use thermalize_momenta")
            thermalize_momenta(a, temperature_K=500, rng=np.random.default_rng(7))
        thermalize_momenta(b, temperature_K=500, rng=np.random.default_rng(7))
        assert np.array_equal(a.get_momenta(), b.get_momenta())
        assert 300 < a.get_temperature() < 700    # 108 atoms: a loose band around 500 K


class TestNoDeprecatedAseCellFilter:
    """cell_filter="cubic" avoids ExpCellFilter (deprecated in ASE 3.23) and keeps
    its convergence criterion on the pressure (Tier 2)."""

    def test_cubic_relax_keeps_shape_and_pressure_tolerance(self, tmp_path, monkeypatch):
        import warnings
        from ase import units
        from ase.calculators.emt import EMT
        from ase.filters import FrechetCellFilter
        from amorphgen.pipeline import opt_cell
        from amorphgen.pipeline.random_gen import _build_cell_filter
        monkeypatch.chdir(tmp_path)                    # opt_cell writes to cwd
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
        atoms.rattle(0.05, seed=0)
        atoms.set_cell(atoms.cell * 1.03, scale_atoms=True)
        cfg = {"opt": {"optimizer": "FIRE", "fmax": 0.01, "max_steps": 400,
                       "cell_filter": "cubic"}}
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Use FrechetCellFilter")
            assert isinstance(_build_cell_filter(atoms.copy(), "cubic"), FrechetCellFilter)
            out = opt_cell.run(atoms, cfg_override=cfg, calc=EMT())
        assert "Converged" in (tmp_path / "stage1_opt.log").read_text()
        a, b, c, al, be, ga = out.cell.cellpar()
        assert np.allclose([b, c], a) and np.allclose([al, be, ga], 90.0)
        # The cell rows of the forces are the virial, V * P, as with ExpCellFilter:
        # converged means |P| V < fmax (0.004 GPa here). Frechet's default scale,
        # 1 / number of atoms, let FIRE stop at 0.09 GPa.
        P = -np.trace(out.get_stress(voigt=False)) / 3
        assert abs(P) * out.get_volume() < 0.01, f"P = {P / units.GPa:.4f} GPa"


class TestReviewFixesPhysics:
    """Regressions for ramp rate, smoothing edges, block averaging,
    torn checkpoints and case-insensitive model names."""

    def test_ramp_rate_is_exact(self):
        # 3000 -> 300 K, T_step 1000, 1000 steps per segment at 1 fs = 3 ps -> 900 K/ps
        temps = resolve_ramp(3000, 300, 1000)
        assert temps == [2000.0, 1000.0, 300.0]           # no segment at T_start
        assert 2700 / (len(temps) * 1000 * 1e-3) == pytest.approx(900.0)

    def test_smoothed_rdf_has_no_edge_dip(self):
        from ase.build import bulk
        from amorphgen.analysis.rdf import compute_rdf
        a = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((4, 4, 4)); a.rattle(0.2, seed=0)
        raw = np.array(compute_rdf([a], pair="Cu-Cu", rmax=7.0, nbins=350, sigma=0.0)["g_r"])
        sm = np.array(compute_rdf([a], pair="Cu-Cu", rmax=7.0, nbins=350, sigma=0.05)["g_r"])
        assert sm[-1] > 0.8 * raw[-10:].mean()             # zero-padding gave ~0.5x

    def test_block_average_test_passes_on_equilibrated_noise(self, tmp_path):
        from amorphgen.utils.equilibration import block_average_test
        rng = np.random.default_rng(0); passed = 0
        for k in range(10):
            e = -300.0 + 1.0 * rng.normal(size=4000)          # stationary, uncorrelated
            p = tmp_path / f"run{k}.log"
            with open(p, "w") as fh:
                fh.write("    Step     Time_ps       T_K       Epot_eV       Ekin_eV       Etot_eV      Vol_A3\n" + "-" * 80 + "\n")
                for s, ep in enumerate(e):
                    fh.write(f"{s*100:8d} {s*0.05:10.4f} {300.0:8.1f} {ep:12.4f} {10.0:12.4f} {ep+10:12.4f} {1000.0:10.2f}\n")
            ok, _ = block_average_test(str(p), n_atoms=100)
            passed += ok
        assert passed >= 8        # old threshold passed ~35 % of such runs

    def test_torn_last_frame_is_salvaged(self, tmp_path):
        from ase.build import bulk
        from ase.io import write
        a = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
        p = tmp_path / "t.xyz"; write(str(p), [a, a, a], format="extxyz")
        with open(p, "a") as fh:                            # half-written 4th frame
            fh.write('32\nLattice="7.2 0 0 0 7.2 0 0 0 7.2" Properties=species:S:1:pos:R:3\nCu 0 0 0\n')
        from amorphgen.utils.common import read_md_checkpoint
        with pytest.warns(UserWarning, match="incomplete"):
            ck = read_md_checkpoint(str(p))
        assert ck is not None and ck[1] == 200              # 3 good frames kept
        from ase.io import read
        assert len(read(str(p), index=":")) == 3            # file truncated to good frames

    def test_model_names_are_case_insensitive(self):
        from amorphgen.utils.calculators import _ci_get, MACE_FOUNDATION_MODELS, SEVENNET_MODELS
        assert _ci_get(MACE_FOUNDATION_MODELS, "MACE-MPA-0") == _ci_get(MACE_FOUNDATION_MODELS, "mace-mpa-0")
        assert _ci_get(SEVENNET_MODELS, "7NET-MF-OMPA") == _ci_get(SEVENNET_MODELS, "7net-mf-ompa")
        assert _ci_get(MACE_FOUNDATION_MODELS, "/some/path.model") == "/some/path.model"


def test_torn_traj_format_repair_keeps_binary_format(tmp_path):
    """A traj_format: traj trajectory keeps the default *_traj.xyz name; the
    torn-frame repair must rewrite it as ASE traj, not as extxyz."""
    from ase.build import bulk
    from ase.io.trajectory import Trajectory
    from amorphgen.utils.common import read_md_checkpoint
    from ase.io import read
    p = tmp_path / "stage4_eq_traj.xyz"
    t = Trajectory(str(p), "w")
    for _ in range(3):
        t.write(bulk("Cu", cubic=True))
    t.close()
    import os
    n = os.path.getsize(p)
    with open(p, "r+b") as fh:
        fh.truncate(int(n * 0.85))                   # torn last frame from a walltime kill
    with pytest.warns(UserWarning, match="incomplete"):
        res = read_md_checkpoint(str(p), interval=100)
    assert res is not None and res[1] == 100          # 2 complete frames -> 100 steps done
    assert p.read_bytes()[:8] == b"- of Ulm"          # rewritten as a binary trajectory, not extxyz
    assert len(read(str(p), index=":")) == 2


def test_run_index_sources(tmp_path, monkeypatch):
    """run_NNNN/ cwd, then SLURM_ARRAY_TASK_ID, then 0; an explicit config
    run_index beats them all, so array tasks sharing a --seed differ."""
    from amorphgen.utils.common import run_index_from_cwd, run_index_for, stage_rng
    d = tmp_path / "run_0007"; d.mkdir(); monkeypatch.chdir(d)
    # a pipeline run inside run_NNNN is banded, so it cannot be mistaken for a
    # batch run of snapshot_0007 (which keeps the plain local index 7)
    from amorphgen.utils.common import scoped_run_index as _s
    assert run_index_from_cwd() == _s(0, 7, "pipeline") != 7
    e = tmp_path / "quench_runs"; e.mkdir(); monkeypatch.chdir(e)
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    assert run_index_from_cwd() == 0
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "12")
    # the array task and an explicit --run-index live in their own bands, so a
    # task id can never be mistaken for a run_NNNN directory or a snapshot number
    from amorphgen.utils.common import scoped_run_index, _INDEX_BAND
    assert run_index_from_cwd() == scoped_run_index(0, 12, "pipeline-slurm") >= 2 * _INDEX_BAND
    assert run_index_for({}) == scoped_run_index(0, 12, "pipeline-slurm")
    assert run_index_for({"run_index": 3}) == scoped_run_index(0, 3, "pipeline")
    assert run_index_for({"seed_index": scoped_run_index(7, 1, "batch")}) == \
        scoped_run_index(7, 1, "batch")          # batch hands its index over ready-banded
    a = stage_rng(5, 4, run_index_for({})).random(3)
    b = stage_rng(5, 4, run_index_for({"run_index": 3})).random(3)
    assert not np.allclose(a, b)
