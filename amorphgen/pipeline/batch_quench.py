"""
amorphgen.pipeline.batch_quench
--------------------------------
Run a subset of pipeline stages independently on each of N input
structures, producing a library of amorphous candidates.

Typical use cases:

* **MQ snapshot quench** (default ``stages=[5, 6, 7]``): take N snapshots
  extracted from a Stage 4 high-T equilibration trajectory and quench each
  through stages 5 (cooling) -> 6 (low-T eq) -> 7 (final opt).
* **Hybrid workflow** (``stages=[4, 5, 6, 7]``): take N already-disordered
  inputs (e.g. ``--random-gen`` outputs), anneal at high T, then quench.

Stage numbers follow the canonical 7-stage pipeline:
4 = eq_high, 5 = quench, 6 = eq_low, 7 = final_opt.
"""

from __future__ import annotations

import os
import json
import numpy as np
import re
from copy import deepcopy

from ase.io import read, write, iread


def _run_seed_index(snap_file: str, loop_idx: int, explicit=None) -> int:
    """Index that feeds one run's MD seed stream (velocities, thermostat noise).

    The run's LOCAL identity is the number in its filename when it has one and
    the position in the loop otherwise. Extracted names (``snapshot_NNNN``) and
    the generated names a hybrid ensemble is fed (``random_NNNN``,
    ``struct_NNNN``, ``hybrid_NNNN``) all count. Using the filename number keeps
    a run's seed stable when the input set changes: adding a file to the
    directory, or resuming with a different selection, must not give
    ``run_0007`` a different seed halfway through. A name outside that set falls
    back to the loop position, which is stable only for a fixed input set.

    That local index is then banded by where the run's scope comes from (see
    :func:`~amorphgen.utils.common.scoped_run_index`): an explicit
    ``--run-index`` and a ``SLURM_ARRAY_TASK_ID`` each get their own band, so
    two runs can only share an index when they come from the same source with
    the same local identity.
    """
    from ..utils.common import scoped_run_index
    m = re.match(r"(?:snapshot|random|struct|hybrid)[_-]?(\d+)",
                 os.path.splitext(os.path.basename(snap_file))[0])
    local = int(m.group(1)) if m else loop_idx
    if explicit is not None:
        return scoped_run_index(local, int(explicit), "batch")
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task and task.isdigit():
        return scoped_run_index(local, int(task), "slurm")
    return scoped_run_index(local)


def _run_number(snap_file: str, fallback_idx: int) -> int:
    """The number that names a snapshot's run directory (see :func:`_run_dir_name`)."""
    base = os.path.splitext(os.path.basename(snap_file))[0]
    m = re.match(r"snapshot[_-]?(\d+)", base)
    return int(m.group(1)) if m else fallback_idx


def _run_dir_name(snap_file: str, fallback_idx: int) -> str:
    """Pick a self-documenting run-dir name from a snapshot filename.

    ``snapshot_0007_frame00184.extxyz`` -> ``run_0007``.
    If no leading ``snapshot_NNNN`` index is parseable, fall back to
    ``run_{fallback_idx:04d}`` so the loop's enumerate index is preserved.
    """
    return f"run_{_run_number(snap_file, fallback_idx):04d}"

from ..utils import get_calculator, merge_config
from ..configs import DEFAULT_CONFIG
from . import quench, equilibrate, final_opt


# What one run's outputs were made from, checked before a resume reuses them.
_RESUME_RECORD = "batch_resume.json"
_STAGE_SECTIONS = {4: "eq_high", 5: "quench", 6: "eq_low", 7: "final_opt"}


def _resume_record(snap_file, stages, cfg, engine, seed_index, calc=None) -> dict:
    """The inputs a batch run's outputs depend on (#88).

    A light record: the input file's hash, the settings of the requested
    stages (stage 7 with ``final_opt`` merged over ``opt``), the seed and the
    run's seed index, the precision and guards, and the model by name and
    file hash, or by class for a calculator passed in. The device is left
    out: a run may resume on other hardware.
    """
    from ..utils.calculators import potential_kwargs
    from ..utils.persistence import sha256_file
    from .manifest import _json_value

    settings = {}
    for stage in stages:
        section = _STAGE_SECTIONS.get(stage)
        if section == "final_opt":
            settings[section] = merge_config(cfg["opt"], cfg.get("final_opt"))
        elif section is not None:
            settings[section] = cfg.get(section)
    if calc is not None:
        cls = type(calc)
        model = {"calculator": f"{cls.__module__}.{cls.__qualname__}"}
        program = getattr(calc, "amorphgen_program", None)
        if isinstance(program, dict):
            model.update(program)
    else:
        path = cfg.get("model_path")
        model = {"name": cfg.get("model"),
                 "path": os.path.abspath(path) if path else None,
                 "sha256": sha256_file(path) if path and os.path.isfile(path) else None,
                 **potential_kwargs(cfg)}
    return _json_value({
        "schema_version": 1, "engine": engine,
        "input_sha256": sha256_file(snap_file), "stages": list(stages),
        "settings": settings, "seed": cfg.get("seed"), "seed_index": seed_index,
        "default_dtype": cfg.get("default_dtype"), "safety": cfg.get("safety"),
        "repulsive_core": cfg.get("repulsive_core"), "model": model,
    })


def _has_outputs(run_dir) -> bool:
    import glob
    return bool(glob.glob(os.path.join(run_dir, "final_amorphous.*"))
                or glob.glob(os.path.join(run_dir, "stage[4-7]*")))


def _check_resume_record(run_dir, record, label) -> None:
    """Refuse to resume a run whose input, settings or model changed.

    A run with outputs but no record (started by v1.0.0, before records
    existed) resumes unchecked, with a warning.
    """
    import warnings
    from ..utils.persistence import changed_settings

    path = os.path.join(run_dir, _RESUME_RECORD)
    if not os.path.isfile(path):
        if _has_outputs(run_dir):
            warnings.warn(f"[{label}] has no {_RESUME_RECORD}, so its input, settings and "
                          f"model cannot be checked; resuming it unchecked", stacklevel=3)
        return
    try:
        with open(path) as fh:
            previous = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ValueError(f"[{label}] cannot read {path}: {exc}") from exc
    if not isinstance(previous, dict) or previous.get("schema_version") != 1:
        raise ValueError(f"[{label}] unsupported resume record {path}")
    changes = changed_settings(previous, record)
    if changes:
        raise ValueError(
            f"[{label}] cannot resume: {', '.join(changes)} changed since this run "
            f"started (recorded in {path}). Restore them, use a new work directory, "
            f"or run without resume to start these runs over.")


def _write_resume_record(run_dir, record) -> None:
    from ..utils.persistence import atomic_write_text
    os.makedirs(run_dir, exist_ok=True)
    atomic_write_text(os.path.join(run_dir, _RESUME_RECORD),
                      json.dumps(record, indent=2, sort_keys=True) + "\n")


def run(snapshot_files: list[str],
        n_runs: int | None = None,
        select: str = "uniform",
        cfg_override: dict | None = None,
        work_dir: str = "batch_quench",
        stages: list[int] | None = None,
        calc=None,
        resume: bool = False):
    """
    Batch quench multiple snapshots.

    Parameters
    ----------
    snapshot_files : list of str
        Paths to snapshot structure files.
    n_runs : int, optional
        Number of runs (defaults to len(snapshot_files)).
    select : str
        How to select snapshots: "uniform" or "last".
    cfg_override : dict, optional
    work_dir : str
        Base output directory.
    stages : list of int
        Which stages to run per snapshot. Stage numbers follow the canonical
        7-stage pipeline: 4=eq_high, 5=quench, 6=eq_low, 7=final_opt.
        Default ``[5, 6, 7]`` (quench + eq_low + final_opt — the standard
        post-Stage-4 batch workflow). Include 4 when starting from random /
        already-disordered structures that need to be annealed first
        (the 'hybrid' workflow).
    calc : ASE calculator, optional
    resume : bool
        If True, skip runs whose final output already exists.
    """
    if stages is None:
        stages = [5, 6, 7]

    global_cfg = merge_config(DEFAULT_CONFIG, cfg_override)
    os.makedirs(work_dir, exist_ok=True)

    if n_runs is None:
        n_runs = len(snapshot_files)

    # Select subset
    from ..utils.common import select_frame_indices
    n_available = len(snapshot_files)
    # Retain the batch API's historical non-uniform -> trailing selection.
    indices = select_frame_indices(n_available, n_runs,
                                   "uniform" if select == "uniform" else "last")
    selected = [snapshot_files[i] for i in indices]

    injected = calc
    # Build calculator once
    if calc is None:
        from ..utils.common import resolve_device
        from ..utils.calculators import calculator_kwargs
        arguments = calculator_kwargs(global_cfg)
        arguments["device"] = resolve_device(arguments["device"])
        calc = get_calculator(**arguments)

    bar = "=" * 65
    print(f"\n{bar}")
    print(f"  Batch quench: {len(selected)} runs, stages {stages}")
    print(f"  Output: {work_dir}/")
    print(f"{bar}\n")

    # v1.0.0rc2: when the caller passes exactly ONE snapshot (typical of
    # SLURM array workflows where each task processes a single input),
    # skip the per-run ``run_NNNN/`` subdir and write outputs directly
    # to ``work_dir``. Multi-snapshot runs (typical local use) still get
    # the ``run_NNNN/`` separation between runs.
    single_run = len(selected) == 1

    results = []
    # fail fast: an out-of-range snapshot number must stop the batch before any
    # run starts, not when its turn comes after hours of MD
    # A resume must also reuse only outputs made from the same input,
    # settings and model: check every run before any starts.
    records = []
    for i, snap_file in enumerate(selected):
        seed_index = _run_seed_index(snap_file, i,
                                     cfg_override.get("run_index") if cfg_override else None)
        records.append(_resume_record(snap_file, stages, global_cfg, "ase",
                                      seed_index, calc=injected))
        if resume:
            run_name = _run_dir_name(snap_file, fallback_idx=i)
            _check_resume_record(work_dir if single_run else os.path.join(work_dir, run_name),
                                 records[-1], work_dir if single_run else run_name)

    for i, snap_file in enumerate(selected):
        run_name = _run_dir_name(snap_file, fallback_idx=i)
        run_dir = work_dir if single_run else os.path.join(work_dir, run_name)
        final_output = os.path.join(run_dir, "final_amorphous.xyz")
        legacy_final = os.path.join(run_dir, "final_amorphous.extxyz")

        if resume and (os.path.isfile(final_output) or os.path.isfile(legacy_final)):
            existing = final_output if os.path.isfile(final_output) else legacy_final
            label = work_dir if single_run else run_name
            print(f"  [{label}] Already complete -- skipping.")
            results.append(read(existing))
            continue

        _write_resume_record(run_dir, records[i])
        target = work_dir if single_run else f"{run_name}/"
        print(f"\n  {'-' * 60}")
        print(f"  Run {i+1:04d} / {len(selected)}  <-  {os.path.basename(snap_file)}  ->  {target}")
        print(f"  {'-' * 60}")

        atoms = read(snap_file)
        atoms.calc = calc
        orig_dir = os.getcwd()
        os.chdir(run_dir)
        run_cfg = dict(cfg_override or {})
        run_cfg["seed_index"] = _run_seed_index(
            snap_file, i, cfg_override.get("run_index") if cfg_override else None)

        try:
            # MD stages get the resume flag for FRAME-level resume within
            # this run: safe because we chdir into the per-run directory
            # above, so a run can only ever see its own stage trajectories.
            # A stage whose trajectory is already complete resumes with 0
            # remaining steps (cheap skip); optimisation (7) restarts whole.
            for s in stages:
                from ..utils.preemption import stop_if_requested
                stop_if_requested()
                if s == 4:
                    atoms = equilibrate.run(atoms, cfg_override=run_cfg,
                                            calc=calc, stage="high",
                                            resume=resume)
                elif s == 5:
                    atoms = quench.run(atoms, cfg_override=run_cfg,
                                       calc=calc, resume=resume)
                elif s == 6:
                    atoms = equilibrate.run(atoms, cfg_override=run_cfg,
                                            calc=calc, stage="low",
                                            resume=resume)
                elif s == 7:
                    atoms = final_opt.run(atoms, cfg_override=run_cfg, calc=calc)
                else:
                    raise ValueError(
                        f"batch_quench: unknown stage {s}. "
                        f"Allowed: 4 (eq_high), 5 (quench), 6 (eq_low), 7 (final_opt)."
                    )
        finally:
            os.chdir(orig_dir)

        write(final_output, atoms, format="extxyz")
        results.append(atoms)
        from ..utils.common import compute_density_gcm3
        d = compute_density_gcm3(atoms)
        print(f"  [{run_name}] Done -> {final_output}  density={d:.2f} g/cm3")

    print(f"\n{bar}")
    print(f"  Batch complete: {len(results)} structures generated")
    print(f"{bar}\n")
    return results


def _batched_stage_checkpoint(dirs, logname, trajname, endname, n_steps, interval, resume,
                              validate=None):
    """Frame-level resume for one batched MD stage across a chunk of runs.

    Returns ``(start_atoms, done_steps, complete)``:

    * ``complete`` is True when every run already has the stage's end file,
      so the stage is skipped and the next one starts from those files;
    * otherwise ``done_steps`` is the largest multiple of ``interval`` that
      EVERY run's ``stageN_*_traj.xyz`` has reached.  Runs that got further
      (a kill mid-write hits the chunk unevenly) are truncated to it so the
      chunk stays synchronised, and ``start_atoms`` are the frames at that
      step with momenta.  ``(None, 0, False)`` means start from scratch.
    """
    if not resume:
        return None, 0, False
    if all(os.path.isfile(os.path.join(d, endname)) for d in dirs):
        selected = [read(os.path.join(d, endname)) for d in dirs]
        if validate is not None:
            selected = validate(selected)
        return selected, n_steps, True
    frames = []
    for d in dirs:
        path = os.path.join(d, trajname)
        if not os.path.isfile(path):
            return None, 0, False
        fr = []
        try:
            for atoms in iread(path, index=":"):      # tolerate a torn last frame
                fr.append(atoms)
        except Exception:
            pass
        frames.append(fr)
    n_common = min(len(f) for f in frames)
    if n_common == 0:
        return None, 0, False
    # the last block of a stage may be shorter than ``interval`` (frame k sits
    # at step min(k * interval, n_steps)), so clamp; a trajectory that reached
    # the end but lost its end file (killed while writing it) counts as complete
    done = min(n_common * interval, n_steps)
    selected = [fr[n_common - 1] for fr in frames]
    if validate is not None:
        selected = validate(selected)
    if done >= n_steps:
        for d, atoms in zip(dirs, selected):
            if not os.path.isfile(os.path.join(d, endname)):
                write(os.path.join(d, endname), atoms, format="extxyz")
        return selected, n_steps, True
    for d, fr in zip(dirs, frames):
        if len(fr) > n_common:                   # ran ahead of the chunk, or torn: cut back
            write(os.path.join(d, trajname), fr[:n_common], format="extxyz")
        logpath = os.path.join(d, logname)
        if os.path.isfile(logpath):
            with open(logpath) as fh:
                lines = fh.read().splitlines()
            is_row = [bool(l.strip()) and l.split()[0].isdigit() for l in lines]
            head = [l for l, r in zip(lines, is_row) if not r]
            body = [l for l, r in zip(lines, is_row) if r][:n_common]
            with open(logpath, "w") as fh:
                fh.write("\n".join(head + body) + "\n")
    return selected, done, False


def run_torchsim(snapshot_files: list[str], cfg_override: dict | None = None,
                 work_dir: str = "batch_quench", stages: list[int] | None = None,
                 resume: bool = False, batch_size: int | None = None) -> list[str]:
    """Batched torch-sim version of :func:`run` for the hybrid workflow.

    All runs advance together through the NVT stages (4 = eq_high,
    5 = quench, 6 = eq_low) in one batched integration, then stage 7 is a
    batched relaxation. Per-run directories, log and trajectory names match
    the ASE path. Resume is at run level (runs with ``final_amorphous.xyz``
    are skipped). NPT stages are not supported by this engine.

    Returns the list of ``final_amorphous.xyz`` paths.
    """
    from ..utils.common import resolve_ramp_schedule
    from ..utils.torchsim_engine import build_model, batch_relax
    from ..utils.torchsim_md import batch_nvt, _RunWriter
    from ..utils.common import TRAJ_LOG_INTERVAL
    from ..utils.md_diagnostics import write_stage_diagnostics

    stages = stages or [4, 5, 6, 7]
    cfg = merge_config(DEFAULT_CONFIG, cfg_override)
    for key, st in (("eq_high", 4), ("quench", 5), ("eq_low", 6)):
        if st in stages and str(cfg[key].get("ensemble", "NVT")).upper() != "NVT":
            raise ValueError(f"torch-sim engine: stage {st} ({key}) must be NVT "
                             f"(got {cfg[key].get('ensemble')}); NPT stages need the ASE engine.")
    os.makedirs(work_dir, exist_ok=True)
    seed = cfg.get("seed")
    # the batched engine runs a whole chunk on one noise stream, so the index
    # that has to separate jobs is the JOB's: --run-index, or the SLURM array
    # task. An explicit --run-index lands in the same band as the ASE path; a
    # bare SLURM array task does not, because run_index_for bands it as
    # "pipeline-slurm" with local 0 while the ASE path uses the "slurm" band
    # with the snapshot number. That costs nothing here: one chunk is one
    # stream, so there is no per-snapshot index for it to agree with.
    from ..utils.common import run_index_for, scoped_run_index
    _explicit = cfg.get("run_index")
    job_index = (scoped_run_index(0, int(_explicit), "batch")   # same band as the ASE path
                 if _explicit is not None else run_index_for(cfg))
    batch_size = batch_size or (cfg.get("opt", {}) or {}).get("batch_size") or "auto"

    runs = []                      # (run_dir, snapshot_file, run number)
    finals = []
    records = {}
    for i, f in enumerate(snapshot_files):
        number = _run_number(f, fallback_idx=i)
        run_dir = os.path.join(work_dir, _run_dir_name(f, fallback_idx=i))
        records[run_dir] = _resume_record(f, stages, cfg, "torchsim", job_index)
        if resume:
            _check_resume_record(run_dir, records[run_dir], os.path.basename(run_dir))
        final = os.path.join(run_dir, "final_amorphous.xyz")
        if resume and os.path.isfile(final):
            finals.append(final)
            continue
        runs.append((run_dir, f, number))
    if resume and finals:
        print(f"  [Resume] {len(finals)} run(s) already complete, {len(runs)} to do")
    if not runs:
        return finals
    for run_dir, _, _ in runs:
        _write_resume_record(run_dir, records[run_dir])

    model = build_model(cfg.get("model", "mace-mpa-0"), device=cfg.get("device", "auto"),
                        model_path=cfg.get("model_path"), classical_params=cfg.get("classical_params"),
                        dtype="float64" if cfg.get("default_dtype") in (None, "auto") else cfg["default_dtype"],
                        accelerator=cfg.get("accelerator"), turbomace_params=cfg.get("turbomace_params"))

    def validate_checkpoint(frames):
        """Re-evaluate resumed frames before writing any reconstructed output."""
        import torch
        import torch_sim as ts
        from ..utils.repulsion import wrap_torch_model
        from ..utils.torchsim_engine import _TorchSafetyBridge
        guard = _TorchSafetyBridge(frames, cfg.get("safety"), "torch-sim resumed checkpoint")
        checked_model = guard.wrap_model(wrap_torch_model(model, cfg.get("repulsive_core")))
        state = guard.attach(ts.initialize_state(frames, model.device, model.dtype), model)
        state.atom_extras["momenta"] = torch.as_tensor(
            np.concatenate([atoms.get_momenta() for atoms in frames]),
            device=model.device, dtype=model.dtype)
        return guard.check(state, checked_model(state))

    size_file = os.path.join(work_dir, "batch_size.json")
    if str(batch_size).lower() == "auto" and resume and os.path.isfile(size_file):
        with open(size_file) as fh:
            batch_size = json.load(fh)["batch_size"]     # same chunking as the killed job
        print(f"  [Resume] chunk size {batch_size} taken from {size_file}")
    if str(batch_size).lower() == "auto":
        from ..utils.torchsim_engine import estimate_batch_size
        batch_size = estimate_batch_size(model, [read(f) for _, f, _ in runs[:4]], fraction=0.5,
                                         md=True, fallback=16, safety=cfg.get("safety"),
                                         repulsive_core=cfg.get("repulsive_core"))
    batch_size = int(batch_size)
    with open(size_file, "w") as fh:
        json.dump({"batch_size": batch_size}, fh)
    bar = "=" * 65
    print(f"\n{bar}\n  Batch quench (torch-sim engine): {len(runs)} runs, stages {stages}, "
          f"chunks of {batch_size}\n  Output: {work_dir}/\n{bar}")

    for c0 in range(0, len(runs), batch_size):
        chunk = runs[c0:c0 + batch_size]
        # The chunk's noise stream is keyed by the number that names its first
        # run directory, the identity resume goes by. Its position among the
        # unfinished runs would repeat a finished chunk's stream on resume (#87).
        stream = chunk[0][2]
        dirs = [d for d, _, _ in chunk]
        atoms = [read(f) for _, f, _ in chunk]
        if len(runs) > batch_size:
            print(f"  [torch-sim] chunk {c0 // batch_size + 1}/{(len(runs) + batch_size - 1) // batch_size}")

        for stage, section, stem, endname in (
            (4, "eq_high", "stage4_eq", "stage4_eq.xyz"),
            (5, "quench", "stage5_quench", "stage5_quenched.xyz"),
            (6, "eq_low", "stage6_eq", "stage6_eq.xyz"),
        ):
            if stage not in stages:
                continue
            c = cfg[section]
            dt = float(c.get("timestep", 0.5))
            if stage == 5:
                temps, spt = resolve_ramp_schedule(
                    c["T_start"], c["T_end"], float(c.get("T_step", -100)),
                    timestep_fs=dt, rate=c.get("rate"),
                    steps_per_T=int(c.get("steps_per_T", 1000)))
                temperatures = np.repeat(temps, spt)
                n = len(temperatures)
            else:
                temperatures = float(c["T"])
                n = int(c["steps"])

            def diagnose_stage():
                for directory in dirs:
                    write_stage_diagnostics(
                        os.path.join(directory, stem + ".log"),
                        os.path.join(directory, stem + "_traj.xyz"),
                        timestep_fs=dt, stage=stage, engine="torchsim",
                        T_target=None if stage == 5 else float(c["T"]),
                        temperatures=temps if stage == 5 else None,
                        steps_per_T=spt if stage == 5 else None)

            start, done, complete = _batched_stage_checkpoint(
                dirs, stem + ".log", stem + "_traj.xyz", endname,
                n, TRAJ_LOG_INTERVAL, resume, validate=validate_checkpoint)
            if complete:
                print(f"  [Stage {stage}] already complete for this chunk -- skipping")
                atoms = start
                diagnose_stage()
                continue
            if start is not None:
                print(f"  [Stage {stage}] resuming from step {done}/{n}")
                atoms = start
            ws = [_RunWriter(d, stem + ".log", stem + "_traj.xyz",
                             append=done > 0, step_offset=done) for d in dirs]
            if stage == 5:
                print(f"  [Stage 5] quench {c['T_start']} -> {c['T_end']} K, "
                      f"{len(temps)} segments x {spt} steps"
                      + (f" (from step {done})" if done else ""))
                temperatures = temperatures[done:]
            else:
                print(f"  [Stage {stage}] NVT {c['T']} K, {n - done} steps")
            atoms = batch_nvt(
                atoms, model, temperatures, n - done, timestep_fs=dt,
                friction=float(c.get("friction", 0.01)), seed=seed,
                stage=stage, tag=stream * 1_000_000 + done, run_index=job_index,
                writers=ws, safety=cfg.get("safety"),
                repulsive_core=cfg.get("repulsive_core"))
            diagnose_stage()
            for d, a in zip(dirs, atoms):
                write(os.path.join(d, endname), a, format="extxyz")
        if 7 in stages:
            # as in opt_cell: a partial final_opt overrides single opt values
            c = merge_config(cfg["opt"], cfg.get("final_opt"))
            print(f"  [Stage 7] batched relaxation, fmax {c.get('fmax', 0.01)}, cell filter {c.get('cell_filter', 'cubic')}")
            for a in atoms:
                a.set_momenta(np.zeros_like(a.positions))
            atoms = batch_relax(atoms, model, fmax=float(c.get("fmax", 0.01)), max_steps=int(c.get("max_steps", 1000)),
                                cell_filter=str(c.get("cell_filter", "cubic")), optimizer=str(c.get("optimizer", "LBFGS")),
                                pressure_tol_gpa=float(c.get("pressure_tol_gpa", 0.02)),
                                safety=cfg.get("safety"), repulsive_core=cfg.get("repulsive_core"))
            for d, a in zip(dirs, atoms):
                write(os.path.join(d, "stage7_opt.xyz"), a, format="extxyz")
        for d, a in zip(dirs, atoms):
            final = os.path.join(d, "final_amorphous.xyz")
            write(final, a, format="extxyz"); finals.append(final)
    return finals
