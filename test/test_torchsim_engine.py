"""Optional torch-sim batched relaxation engine (Tier 2: torch-sim's LJ model on CPU).

Skipped when torch-sim is not installed (pip install "amorphgen[torchsim]").
"""

import os
import sys

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write, read

from amorphgen_test_helpers import rattled_cu as _rattled_cu

ts = pytest.importorskip("torch_sim")

from amorphgen.utils.torchsim_engine import build_model, batch_relax  # noqa: E402
from amorphgen.pipeline.opt_cell import batch_optimize  # noqa: E402


LJ = {"params": {"Cu-Cu": {"sigma": 2.3, "epsilon": 0.1}}, "cutoff": 6.0}


class TestEngine:
    def test_batch_relax_cubic_keeps_cubic_and_converges(self):
        model = build_model("lennard-jones", device="cpu", classical_params=LJ)
        out = batch_relax([_rattled_cu(k) for k in range(3)], model, fmax=0.05,
                          max_steps=500, cell_filter="cubic", log=lambda *a: None)
        assert len(out) == 3
        for o in out:
            assert np.allclose(o.cell.lengths(), o.cell.lengths()[0], atol=1e-6)
            assert o.info["max_force"] < 0.05
            assert o.calc is not None and np.isfinite(o.get_potential_energy())

    def test_fixed_cell(self):
        model = build_model("lennard-jones", device="cpu", classical_params=LJ)
        ats = [_rattled_cu(k) for k in range(2)]
        out = batch_relax(ats, model, fmax=0.05, max_steps=300, cell_filter="none", log=lambda *a: None)
        assert len(out) == len(ats)
        assert all(np.allclose(o.cell[:], a.cell[:]) for o, a in zip(out, ats))


class TestBatchOptimizeEngine:
    def test_batch_optimize_torchsim_writes_same_outputs(self, tmp_path):
        src = tmp_path / "in"; src.mkdir()
        for k in range(3):
            write(str(src / f"s{k}.xyz"), _rattled_cu(k), format="extxyz")
        cfg = {"model": "lennard-jones", "device": "cpu", "classical_params": LJ,
               "opt": {"fmax": 0.05, "max_steps": 300, "cell_filter": "cubic"}}
        out = batch_optimize(str(src), str(tmp_path / "out"), cfg_override=cfg, engine="torchsim")
        assert len(out) == 3 and all(os.path.exists(p) for p in out)
        assert sorted(os.path.basename(p) for p in out) == ["s0_opt.xyz", "s1_opt.xyz", "s2_opt.xyz"]
        a = read(out[0]); assert np.allclose(a.cell.lengths(), a.cell.lengths()[0], atol=1e-6)
        assert (tmp_path / "out" / "s0_opt.log").exists()

    def test_cli_engine_flag(self, tmp_path, monkeypatch, capsys):
        import yaml
        from amorphgen.cli import main
        src = tmp_path / "in"; src.mkdir()
        for k in range(2):
            write(str(src / f"s{k}.xyz"), _rattled_cu(k), format="extxyz")
        y = tmp_path / "lj.yaml"
        y.write_text(yaml.safe_dump({"model": "lennard-jones", "device": "cpu", "classical_params": LJ,
                                     "opt": {"fmax": 0.05, "max_steps": 200, "cell_filter": "cubic"}}))
        monkeypatch.setattr(sys, "argv", ["amorphgen", "--batch-opt", "--input-dir", str(src),
                                          "--config", str(y), "--engine", "torchsim", "-o", str(tmp_path / "o")])
        main()
        out = capsys.readouterr().out
        assert "torch-sim engine" in out and "[torch-sim] done" in out
        assert (tmp_path / "o" / "s1_opt.xyz").exists()


class TestCellConvergenceAndOptimizer:
    @pytest.mark.parametrize("optimizer", ["lbfgs", "fire"])
    def test_cell_forces_converged(self, optimizer):
        model = build_model("lennard-jones", device="cpu", classical_params=LJ)
        out = batch_relax([_rattled_cu(k) for k in range(2)], model, fmax=0.02, max_steps=800,
                          cell_filter="cubic", optimizer=optimizer, log=lambda *a: None)
        st = ts.io.atoms_to_state(out, device=model.device, dtype=model.dtype)
        stress = model(st)["stress"].detach().cpu().numpy()
        for s in stress:                       # cell converged: |P| < 0.02 GPa
            assert abs(np.trace(s) / 3) * 160.21766 < 0.02

    def test_unknown_optimizer_is_rejected(self):
        model = build_model("lennard-jones", device="cpu", classical_params=LJ)
        with pytest.raises(ValueError, match="optimizer"):
            batch_relax([_rattled_cu(0)], model, optimizer="nelder-mead", log=lambda *a: None)


class TestChunkingAndResume:
    def _inputs(self, tmp_path, n=5):
        src = tmp_path / "in"; src.mkdir()
        for k in range(n):
            write(str(src / f"s{k}.xyz"), _rattled_cu(k), format="extxyz")
        return src

    _CFG = {"model": "lennard-jones", "device": "cpu", "classical_params": LJ,
            "opt": {"fmax": 0.05, "max_steps": 300, "cell_filter": "cubic"}}

    def test_chunks_write_all_outputs(self, tmp_path, capsys):
        src = self._inputs(tmp_path)
        out = batch_optimize(str(src), str(tmp_path / "o"), cfg_override=self._CFG,
                             engine="torchsim", batch_size=2)
        assert len(out) == 5 and all(os.path.exists(p) for p in out)
        assert "chunk 3/3" in capsys.readouterr().out

    def test_resume_skips_existing_and_finishes_the_rest(self, tmp_path, capsys):
        src = self._inputs(tmp_path)
        batch_optimize(str(src), str(tmp_path / "o"), cfg_override=self._CFG, engine="torchsim", batch_size=2)
        os.remove(tmp_path / "o" / "s3_opt.xyz")               # simulate a kill mid-chunk
        out = batch_optimize(str(src), str(tmp_path / "o"), cfg_override=self._CFG,
                             engine="torchsim", batch_size=2, resume=True)
        text = capsys.readouterr().out
        assert "[Resume] 4 already relaxed, 1 to do" in text
        assert len(out) == 5 and (tmp_path / "o" / "s3_opt.xyz").exists()


# ─── phase 2: batched MD ───────────────────────────────────────────────────

class TestBatchNVT:
    def _model(self):
        return build_model("lennard-jones", device="cpu", classical_params=LJ)

    def _cells(self, n=2):
        return [bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)) for _ in range(n)]

    def test_temperature_momenta_and_saved_observables(self, tmp_path):
        from amorphgen.utils.torchsim_md import batch_nvt, _RunWriter
        from amorphgen.utils.common import compute_pressure_GPa, compute_density_gcm3
        m = self._model()
        ws = [_RunWriter(str(tmp_path / f"run_{k:04d}"), "stage4_eq.log", "stage4_eq_traj.xyz") for k in range(2)]
        out = batch_nvt(self._cells(), m, 300.0, n_steps=400, timestep_fs=1.0, seed=1,
                        writers=ws, interval=100, log=lambda *a: None)
        assert all(np.abs(a.get_momenta()).sum() > 0 for a in out)
        assert all(150 < a.get_temperature() < 450 for a in out)            # 32-atom cells: wide band
        assert len(read(str(tmp_path / "run_0000" / "stage4_eq_traj.xyz"), index=":")) == 4
        assert len((tmp_path / "run_0000" / "stage4_eq.log").read_text().splitlines()) == 6   # header(2) + 4 frames
        row = np.loadtxt(tmp_path / "run_0000" / "stage4_eq.log", skiprows=2)[-1]
        assert np.isfinite(row[7])
        assert row[7] == pytest.approx(compute_pressure_GPa(out[0]), abs=5e-7)
        assert row[8] == pytest.approx(compute_density_gcm3(out[0]), abs=5e-7)
        assert "stress" in read(tmp_path / "run_0000" / "stage4_eq_traj.xyz").calc.results
        fresh = m(ts.initialize_state(out, m.device, m.dtype))["stress"].detach().cpu().numpy()
        for atoms, stress in zip(out, fresh):
            np.testing.assert_allclose(atoms.get_stress(voigt=False), stress, atol=1e-12)

    @pytest.mark.parametrize("first_options,second_options,reproduces", [
        ({"seed": 1}, {"seed": 1}, True),
        ({"seed": 1}, {"seed": 2}, False),
        ({"seed": 1}, {"seed": 1, "tag": 1}, False),
        ({"seed": 1}, {"seed": 1, "run_index": 1}, False),
        ({}, {}, False),
    ], ids=["same-seed", "different-seed", "chunk-tag", "run-index", "unseeded"])
    def test_noise_stream_identity(self, tmp_path, first_options, second_options, reproduces):
        """Seed routing needs a few real MD steps, not thermal equilibration."""
        from amorphgen.utils.torchsim_md import batch_nvt, _RunWriter

        model = self._model()

        def run(options, writers=None):
            return batch_nvt(self._cells(), model, 300.0, n_steps=8,
                             timestep_fs=1.0, interval=4, writers=writers,
                             log=lambda *a: None, **options)

        # Saving trajectories must not perturb the seeded dynamics.
        writers = ([_RunWriter(tmp_path / f"run_{index}", "md.log", "md.xyz")
                    for index in range(2)] if reproduces else None)
        first, second = run(first_options, writers), run(second_options)
        if reproduces:
            assert all(len(read(tmp_path / f"run_{index}" / "md.xyz", index=":")) == 2
                       for index in range(2))
        assert len(first) == len(second) == 2
        assert not np.allclose(first[0].get_momenta(), first[1].get_momenta())
        for a, b in zip(first, second):
            if reproduces:
                np.testing.assert_allclose(a.positions, b.positions, rtol=0, atol=1e-12)
                np.testing.assert_allclose(a.get_momenta(), b.get_momenta(), rtol=0, atol=1e-12)
            else:
                assert not np.allclose(a.positions, b.positions)
                assert not np.allclose(a.get_momenta(), b.get_momenta())

    def test_ramp_and_momenta_carry_over(self):
        from amorphgen.utils.torchsim_md import batch_nvt
        m = self._model()
        hot = batch_nvt(self._cells(), m, 600.0, n_steps=300, timestep_fs=1.0, seed=2, log=lambda *a: None)
        cold = batch_nvt(hot, m, np.linspace(600, 100, 400), n_steps=400, timestep_fs=1.0, seed=2, stage=5,
                         log=lambda *a: None)
        assert all(a.get_temperature() < 300 for a in cold)


class TestHybridTorchsim:
    def _setup(self, tmp_path, n=3):
        import yaml
        src = tmp_path / "in"; src.mkdir()
        for k in range(n):
            a = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)); a.rattle(0.1, seed=k)
            write(str(src / f"s{k}.xyz"), a, format="extxyz")
        y = tmp_path / "lj.yaml"
        y.write_text(yaml.safe_dump({"model": "lennard-jones", "device": "cpu", "seed": 5, "classical_params": LJ,
                                     "opt": {"fmax": 0.05, "max_steps": 200, "cell_filter": "cubic"}}))
        return src, y

    _ARGS = ["--timestep", "1.0", "--eq-high-ensemble", "NVT", "--eq-high-T", "600", "--eq-high-steps", "200",
             "--quench-ensemble", "NVT", "--quench-T-start", "600", "--quench-T-end", "300",
             "--quench-T-step", "-150", "--quench-steps-per-T", "50",
             "--eq-low-ensemble", "NVT", "--eq-low-T", "300", "--eq-low-steps", "100", "-C", "cubic"]

    def test_hybrid_ensemble_torchsim_end_to_end_and_resume(self, tmp_path, monkeypatch, capsys):
        from amorphgen.cli import main
        src, y = self._setup(tmp_path)
        base = ["amorphgen", "--hybrid-ensemble", "--input-dir", str(src), "--config", str(y),
                "--engine", "torchsim", "-o", str(tmp_path / "out")] + self._ARGS
        monkeypatch.setattr(sys, "argv", base); main()
        out = capsys.readouterr().out
        assert "Hybrid ensemble complete (torch-sim)" in out
        run0 = tmp_path / "out" / "quench_runs" / "run_0000"
        for f in ("stage4_eq.log", "stage4_eq_traj.xyz", "stage5_quench.log", "stage6_eq.log",
                  "stage7_opt.xyz", "final_amorphous.xyz"):
            assert (run0 / f).exists(), f
        assert sorted(p.name for p in (tmp_path / "out" / "final").glob("*.xyz")) == \
            ["hybrid_0000.xyz", "hybrid_0001.xyz", "hybrid_0002.xyz"]
        monkeypatch.setattr(sys, "argv", base + ["--resume"]); main()
        assert "3 run(s) already complete, 0 to do" in capsys.readouterr().out

    def test_hybrid_defaults_to_nvt_and_refuses_explicit_npt(self, tmp_path, monkeypatch, capsys):
        """DEFAULT_CONFIG stage 4 is NPT; the torch-sim hybrid path switches
        unset stages to NVT and refuses an explicit NPT before starting."""
        from amorphgen.cli import main
        src, y = self._setup(tmp_path, n=1)
        base = ["amorphgen", "--hybrid-ensemble", "--input-dir", str(src), "--config", str(y),
                "--engine", "torchsim", "-o", str(tmp_path / "o1"), "--eq-high-steps", "20",
                "--quench-T-start", "500", "--quench-T-end", "300", "--quench-T-step", "-100",
                "--quench-steps-per-T", "10", "--eq-low-steps", "10", "-C", "cubic"]
        monkeypatch.setattr(sys, "argv", base); main()
        out = capsys.readouterr().out
        assert "MD stages run NVT" in out and "Hybrid ensemble complete (torch-sim)" in out
        monkeypatch.setattr(sys, "argv", base + ["--eq-high-ensemble", "NPT"])
        with pytest.raises(SystemExit):
            main()
        assert "runs NVT only" in capsys.readouterr().out

    def test_npt_stage_is_rejected(self, tmp_path):
        from amorphgen.pipeline.batch_quench import run_torchsim
        src, _ = self._setup(tmp_path, n=1)
        with pytest.raises(ValueError, match="must be NVT"):
            run_torchsim([str(src / "s0.xyz")], cfg_override={"model": "lennard-jones", "device": "cpu",
                         "classical_params": LJ, "eq_high": {"ensemble": "NPT"}}, work_dir=str(tmp_path / "o"))


class TestPhase3:
    """Auto batch size (CPU fallback) and frame-level resume of batched MD."""

    def test_estimate_batch_size_cpu_fallback(self):
        from amorphgen.utils.torchsim_engine import estimate_batch_size
        m = build_model("lennard-jones", device="cpu", classical_params=LJ)
        assert estimate_batch_size(m, [_rattled_cu(0)], fallback=7) == 7
        assert estimate_batch_size(m, [_rattled_cu(0)], md=True) == 16

    # --opt-steps 5: the chunking is under test, not the relaxation
    @pytest.mark.filterwarnings("ignore:All systems have reached the maximum number of steps")
    @pytest.mark.parametrize("batch_size,expected", [
        ("auto", "batch size 16 -> 1 chunk(s)"),
        ("2", "batch size 2 -> 2 chunk(s)"),
    ])
    def test_cli_batch_size(self, tmp_path, monkeypatch, capsys, batch_size, expected):
        """--batch-size accepts 'auto' (CPU -> 16 per chunk) or an integer."""
        from amorphgen.cli import main
        y = tmp_path / "lj.yaml"
        y.write_text("model: lennard-jones\ndevice: cpu\nclassical_params:\n  cutoff: 6.0\n  params:\n"
                     "    Cu-Cu: {sigma: 2.3, epsilon: 0.1}\n")
        # Dilute, unconstrained placement keeps this real CLI integration
        # focused on chunk dispatch instead of dense-packing retries.
        output = tmp_path / "out"
        monkeypatch.setattr(sys, "argv", [
            "amorphgen", "--random-gen", "--composition", "Cu=16", "-n", "3", "--relax",
            "--no-sc", "--target-density", "2", "--max-attempts", "1000", "--retry-mode", "none",
            "--config", str(y), "--engine", "torchsim", "--batch-size", batch_size,
            "-C", "none", "--opt-steps", "5", "--seed", "19", "-o", str(output),
        ])
        main()
        assert expected in capsys.readouterr().out
        initial = sorted((output / "random_initial").glob("*.xyz"))
        relaxed = sorted((output / "random_opt").glob("*.xyz"))
        assert len(initial) == len(relaxed) == 3
        assert all(len(read(path)) == 16 for path in relaxed)

    def _stage4_runs(self, tmp_path, steps=300):
        from amorphgen.pipeline.batch_quench import run_torchsim
        src = [str(tmp_path / f"s{k}.xyz") for k in range(2)]
        for k, p in enumerate(src):
            write(p, _rattled_cu(k, scale=1.0), format="extxyz")
        cfg = {"model": "lennard-jones", "device": "cpu", "seed": 3, "classical_params": LJ,
               "eq_high": {"ensemble": "NVT", "T": 500, "steps": steps, "timestep": 1.0},
               "quench": {"ensemble": "NVT", "T_start": 500, "T_end": 300, "rate": 1000.0, "timestep": 1.0}}
        return run_torchsim, src, cfg, str(tmp_path / "w")

    @staticmethod
    def _log_steps(path):
        with open(path) as fh:
            return [int(l.split()[0]) for l in fh if l.strip() and l.split()[0].isdigit()]

    def test_frame_level_resume_continues_from_common_frame(self, tmp_path, capsys):
        # the resume must keep the protocol (#88), so run it whole and cut the
        # files back to a kill inside stage 4, before its end file was written
        run_torchsim, src, cfg, w = self._stage4_runs(tmp_path, steps=500)
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4, 5, 7], batch_size=2)
        r0, r1 = (os.path.join(w, f"run_000{k}") for k in range(2))
        for r, frames in ((r0, 3), (r1, 2)):                 # run 1 only reached 200 steps
            for f in os.listdir(r):
                if f.startswith(("stage5", "stage7", "final_amorphous")) or f == "stage4_eq.xyz":
                    os.remove(os.path.join(r, f))
            fr = read(os.path.join(r, "stage4_eq_traj.xyz"), index=":")
            write(os.path.join(r, "stage4_eq_traj.xyz"), fr[:frames], format="extxyz")
        frame2 = read(os.path.join(r0, "stage4_eq_traj.xyz"), index=1)
        capsys.readouterr()
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4, 5, 7], batch_size=2, resume=True)
        out = capsys.readouterr().out
        assert "[Stage 4] resuming from step 200/500" in out and "NVT 500 K, 300 steps" in out
        assert "momenta carried over" in out
        for r in (r0, r1):
            assert len(read(os.path.join(r, "stage4_eq_traj.xyz"), index=":")) == 5
            assert self._log_steps(os.path.join(r, "stage4_eq.log")) == [100, 200, 300, 400, 500]
            assert os.path.isfile(os.path.join(r, "final_amorphous.xyz"))
        # run 0's frames beyond the common point were discarded, the common frame kept intact
        assert np.allclose(frame2.get_positions(), read(os.path.join(r0, "stage4_eq_traj.xyz"), index=1).get_positions())
        # second kill inside stage 5: stage 4 is skipped, the ramp continues from the common frame
        for r in (r0, r1):
            for f in ("final_amorphous.xyz", "stage5_quenched.xyz", "stage7_opt.xyz"):
                os.remove(os.path.join(r, f))
            fr = read(os.path.join(r, "stage5_quench_traj.xyz"), index=":")
            write(os.path.join(r, "stage5_quench_traj.xyz"), fr[:1], format="extxyz")
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4, 5, 7], batch_size=2, resume=True)
        out = capsys.readouterr().out
        assert "[Stage 4] already complete for this chunk -- skipping" in out
        assert "[Stage 5] resuming from step 100/200" in out
        for r in (r0, r1):
            assert self._log_steps(os.path.join(r, "stage5_quench.log")) == [100, 200]
            assert os.path.isfile(os.path.join(r, "final_amorphous.xyz"))

    def test_no_resume_starts_fresh(self, tmp_path, capsys):
        run_torchsim, src, cfg, w = self._stage4_runs(tmp_path)
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4], batch_size=2)
        r0 = os.path.join(w, "run_0000"); os.remove(os.path.join(r0, "final_amorphous.xyz"))
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4], batch_size=2)   # no resume: rewrite everything
        assert "resuming" not in capsys.readouterr().out
        assert self._log_steps(os.path.join(r0, "stage4_eq.log")) == [100, 200, 300]

    def test_partial_last_block_and_lost_end_file(self, tmp_path, capsys):
        """A 350-step stage writes frames at 100/200/300/350; resume must clamp to
        the stage length, and a complete trajectory whose end file was lost
        counts as complete (the end file is rewritten from the last frame)."""
        import json
        run_torchsim, src, cfg, w = self._stage4_runs(tmp_path, steps=350)
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4], batch_size=2)
        r0, r1 = (os.path.join(w, f"run_000{k}") for k in range(2))
        for r in (r0, r1):
            assert self._log_steps(os.path.join(r, "stage4_eq.log")) == [100, 200, 300, 350]
            with open(os.path.join(r, "stage4_eq_diagnostics.json")) as fh:
                diagnostics = json.load(fh)
            assert diagnostics["engine"] == "torchsim"
            assert diagnostics["sample_steps"] == [100, 200, 300, 350]
            np.testing.assert_allclose(diagnostics["sample_time_ps"], [.1, .2, .3, .35])
            assert diagnostics["total_time_ps"] == pytest.approx(.25)
            assert os.path.isfile(os.path.join(r, "stage4_eq_diagnostics.txt"))
            os.remove(os.path.join(r, "final_amorphous.xyz")); os.remove(os.path.join(r, "stage4_eq.xyz"))
            os.remove(os.path.join(r, "stage4_eq_diagnostics.json"))
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4], batch_size=2, resume=True)
        out = capsys.readouterr().out
        assert "[Stage 4] already complete for this chunk -- skipping" in out
        for r in (r0, r1):
            assert os.path.isfile(os.path.join(r, "stage4_eq.xyz"))
            assert self._log_steps(os.path.join(r, "stage4_eq.log")) == [100, 200, 300, 350]
            with open(os.path.join(r, "stage4_eq_diagnostics.json")) as fh:
                diagnostics = json.load(fh)
            np.testing.assert_allclose(diagnostics["sample_time_ps"], [.1, .2, .3, .35])
        # now cut both back to 3 frames: 50 steps remain, not -50
        for r in (r0, r1):
            os.remove(os.path.join(r, "final_amorphous.xyz")); os.remove(os.path.join(r, "stage4_eq.xyz"))
            fr = read(os.path.join(r, "stage4_eq_traj.xyz"), index=":")
            write(os.path.join(r, "stage4_eq_traj.xyz"), fr[:3], format="extxyz")
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4], batch_size=2, resume=True)
        assert "resuming from step 300/350" in capsys.readouterr().out
        for r in (r0, r1):
            assert self._log_steps(os.path.join(r, "stage4_eq.log")) == [100, 200, 300, 350]
            with open(os.path.join(r, "stage4_eq_diagnostics.json")) as fh:
                diagnostics = json.load(fh)
            assert diagnostics["sample_steps"] == [100, 200, 300, 350]
            np.testing.assert_allclose(diagnostics["sample_time_ps"], [.1, .2, .3, .35])

    def test_auto_chunk_size_is_persisted_for_resume(self, tmp_path, capsys):
        import json
        run_torchsim, src, cfg, w = self._stage4_runs(tmp_path, steps=100)
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4], batch_size="auto")
        with open(os.path.join(w, "batch_size.json")) as fh:
            assert json.load(fh)["batch_size"] == 16
        with open(os.path.join(w, "batch_size.json"), "w") as fh:
            json.dump({"batch_size": 1}, fh)                  # pretend the probe said 1
        os.remove(os.path.join(w, "run_0000", "final_amorphous.xyz"))
        run_torchsim(src, cfg_override=cfg, work_dir=w, stages=[4], batch_size="auto", resume=True)
        out = capsys.readouterr().out
        assert "[Resume] chunk size 1 taken from" in out and "chunks of 1" in out


class TestSeedReachesTheBatchedEngine:
    """Review round 11: the run index must reach the torch-sim MD path too, or
    two SLURM array tasks with the same --seed draw identical momenta."""

    def test_hybrid_torchsim_uses_the_job_run_index(self, tmp_path, monkeypatch):
        """Through run_torchsim: two jobs differing only by SLURM array task
        must not produce identical structures."""
        import numpy as np
        from ase.build import bulk
        from ase.io import read, write
        from amorphgen.pipeline.batch_quench import run_torchsim
        src = tmp_path / "s.xyz"
        write(str(src), bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)), format="extxyz")
        cfg = {"model": "lennard-jones", "device": "cpu", "seed": 4, "classical_params": LJ,
               "eq_high": {"ensemble": "NVT", "T": 400, "steps": 100, "timestep": 1.0}}
        out = []
        for task in ("1", "2"):
            monkeypatch.setenv("SLURM_ARRAY_TASK_ID", task)
            run_torchsim([str(src)], cfg_override=dict(cfg),
                         work_dir=str(tmp_path / f"w{task}"), stages=[4], batch_size=1)
            runs = sorted((tmp_path / f"w{task}").rglob("stage4_eq.xyz"))
            assert runs, list((tmp_path / f"w{task}").rglob("*"))
            out.append(read(str(runs[0])).get_positions())
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID")
        assert not np.allclose(out[0], out[1])


def test_batch_nvt_langevin_friction_matches_torchsim_enum_integrator():
    """batch_nvt wraps torch-sim's nvt_langevin in a checked (init, step) pair; ts.integrate
    converts unit-carrying kwargs (gamma, 1/ps) only for its Integrator enum, so the wrapped
    path must apply the same factor itself. Without it the friction is ~100x too strong and
    the atoms barely move while the thermostat still reports the target temperature."""
    import torch_sim as ts
    from amorphgen.utils.torchsim_md import batch_nvt, _derive_seed
    atoms = _rattled_cu(0)
    model = build_model("lennard-jones", device="cpu", classical_params=LJ)
    n_steps, T, dt_fs, friction = 300, 1500.0, 1.0, 0.01
    out = batch_nvt([atoms.copy()], model, np.full(n_steps, T), n_steps, timestep_fs=dt_fs,
                    friction=friction, seed=7, log=lambda *a: None)[0]
    state = ts.initialize_state([atoms.copy()], model.device, model.dtype)
    state.rng = _derive_seed(7, 4, 0, 0)
    ref = ts.integrate(system=state, model=model, integrator=ts.Integrator.nvt_langevin,
                       n_steps=n_steps, temperature=T, timestep=dt_fs / 1000.0, gamma=friction * 1000.0)
    L = atoms.cell.lengths()

    def mean_disp(pos):
        d = pos - atoms.positions; d -= np.round(d / L) * L
        return np.sqrt((d ** 2).sum(1)).mean()

    d_wrapped, d_enum = mean_disp(out.positions), mean_disp(ref.positions.cpu().numpy())
    # The two paths are seeded alike but integrate in different blocks, so compare the
    # diffusive displacement, not the trajectory: with the friction factor missing the
    # wrapped path moves ~3x less.
    assert d_enum > 0.3
    assert 0.6 < d_wrapped / d_enum < 1.6, f"wrapped {d_wrapped:.2f} A vs torch-sim {d_enum:.2f} A"
