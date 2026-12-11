"""Batched NVT molecular dynamics through torch-sim (optional engine, phase 2).

Runs many structures at once through torch-sim's NVT-Langevin integrator and
returns plain ASE ``Atoms`` (with momenta), writing per-run logs and extxyz
trajectories in the same format and file names as the ASE stages, so
``--analyse``, ``--resume`` (run level) and the ensemble collector are
unchanged.

Units: torch-sim's *internal* units are ASE's (eV, Å, amu, ASE time unit), so
momenta pass through without conversion; its public API takes the timestep in
ps, temperatures in K and the Langevin friction in 1/ps.

Not supported here: NPT stages (torch-sim has only Langevin NPT, which is not
what the ASE path uses). The batch-quench driver resumes from synchronized
per-run trajectory blocks.
"""
from __future__ import annotations

import os
import time

import numpy as np

from .torchsim_engine import _require, resolve_torch_device, _TorchSafetyBridge  # noqa: F401
from .common import (TRAJ_LOG_INTERVAL, compute_density_gcm3,
                     compute_pressure_GPa, format_md_log_row, open_md_log)
from .preemption import stop_if_requested


def _derive_seed(seed, stage: int, tag: int = 0, run_index: int = 0) -> int:
    """Integer seed for torch-sim's state generator, distinct per (seed,
    stage, tag). torch-sim draws initial momenta and Langevin noise from
    ``state.rng`` (NOT torch's global generator), which otherwise starts
    from torch-sim's own fixed default seed, so every batch and every
    resume would get identical velocities and noise. With ``seed=None`` a
    fresh entropy seed is used so chunks and runs are still independent."""
    if seed is None:
        ss = np.random.SeedSequence()
    else:
        ss = np.random.SeedSequence([int(seed), int(stage), int(tag), int(run_index)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


class _RunWriter:
    """Per-run MD log + extxyz trajectory in the ASE-stage format."""

    def __init__(self, run_dir, logname, trajname, append=False, step_offset=0):
        os.makedirs(run_dir, exist_ok=True)
        self.log = os.path.join(run_dir, logname)
        self.traj = os.path.join(run_dir, trajname)
        self.step_offset = int(step_offset)
        with open_md_log(self.log, "a" if append else "w"):
            pass
        if not append:
            if os.path.exists(self.traj):
                os.remove(self.traj)

    def write(self, atoms, step, timestep_fs):
        from ase.io import write
        step = step + self.step_offset
        epot = atoms.get_potential_energy() if atoms.calc is not None else float("nan")
        ekin = atoms.get_kinetic_energy()
        with open(self.log, "a") as fh:
            fh.write(format_md_log_row(step, step * timestep_fs / 1000.0,
                                       atoms.get_temperature(), epot, ekin,
                                       atoms.get_volume(), compute_pressure_GPa(atoms),
                                       compute_density_gcm3(atoms)) + "\n")
        img = atoms.copy(); img.wrap()
        if atoms.calc is not None:
            from ase.calculators.singlepoint import SinglePointCalculator
            img.calc = SinglePointCalculator(img, **{k: v for k, v in atoms.calc.results.items()
                                                    if k in ("energy", "forces", "stress")})
        write(self.traj, img, format="extxyz", append=True)


def _step_unit_factor(key: str) -> float:
    """Unit factor torch-sim applies to a step kwarg of its nvt_langevin integrator.

    ``ts.integrate`` converts unit-carrying kwargs (``gamma``: 1/ps to its
    internal time unit) from what it knows about its own integrators; the
    custom ``(init, step)`` pair used here receives them raw. torch-sim 0.6
    keeps the factors in ``INTEGRATOR_KWARG_UNITS``; torch-sim 0.7 reads them
    from the annotations of the step function.
    """
    try:                                    # torch-sim 0.6
        from torch_sim.integrators import INTEGRATOR_KWARG_UNITS, Integrator
    except ImportError:                     # torch-sim 0.7
        import typing
        from torch_sim.integrators.nvt import nvt_langevin_step
        from torch_sim.units import unit_factor_from_annotation
        hint = typing.get_type_hints(nvt_langevin_step, include_extras=True).get(key)
        factor = unit_factor_from_annotation(hint)
        return 1.0 if factor is None else float(factor)
    meta = INTEGRATOR_KWARG_UNITS.get(Integrator.nvt_langevin, {}).get(key)
    if meta is None:
        return 1.0
    return float(dict(meta.factors).get("step", 1.0))


def batch_nvt(atoms_list, model, temperatures, n_steps: int, timestep_fs: float = 0.5,
              friction: float = 0.01, seed=None, stage: int = 4, tag: int = 0,
              run_index: int = 0, interval: int = TRAJ_LOG_INTERVAL,
              writers=None, log=print, safety=None, repulsive_core=None):
    """Batched NVT-Langevin MD of *atoms_list* for *n_steps*.

    Parameters
    ----------
    temperatures : float or 1-D sequence of length n_steps
        Constant temperature, or a per-step schedule (K) for a ramp.
    friction : float
        Langevin friction in 1/fs (AmorphGen convention; 0.01 = ASE default).
    tag : int
        Extra seed component (chunk identity, resume offset) so every batch of a
        run and every resumed block gets its own noise stream.
    run_index : int
        The job's banded run index (`utils.common.run_index_for`), so two SLURM
        array tasks running the same inputs with the same ``seed`` do not draw
        identical momenta and thermostat noise.
    writers : list[_RunWriter], optional
        One per structure; each receives a frame every *interval* steps.

    Returns the final structures as ASE Atoms with momenta.
    """
    _require()
    stop_if_requested()
    import torch
    import torch_sim as ts
    from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
    from .repulsion import wrap_torch_model
    from .relaxation import clear_relaxation_metadata

    atoms_list = list(atoms_list)
    n = len(atoms_list)
    if n == 0:
        return []
    if int(n_steps) != n_steps or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    if int(interval) != interval or interval < 1:
        raise ValueError("interval must be a positive integer")
    if writers is not None and len(writers) != n:
        raise ValueError("writers must contain one writer per structure")
    # The MD frames no longer describe the relaxed geometry. Keep the caller's
    # original structures intact while dropping inherited convergence results.
    atoms_list = [atoms.copy() for atoms in atoms_list]
    for atoms in atoms_list:
        clear_relaxation_metadata(atoms)
    guard = _TorchSafetyBridge(atoms_list, safety, f"torch-sim NVT stage {stage}")
    T_sched = np.asarray(temperatures, dtype=float)
    if T_sched.ndim == 0:
        T_sched = np.full(int(n_steps), float(T_sched))
    if T_sched.shape != (n_steps,) or not np.isfinite(T_sched).all() or (T_sched < 0).any():
        raise ValueError("temperature schedule must contain n_steps finite nonnegative values")
    dt_ps = float(timestep_fs) / 1000.0
    gamma_ps = float(friction) * 1000.0

    # initial state; momenta carried in from the Atoms if present, else sampled.
    # Seed the state's generator: it is what nvt_langevin_init (momenta) and
    # the Langevin step (noise) use.
    state = guard.attach(ts.initialize_state(atoms_list, model.device, model.dtype), model)
    model = guard.wrap_model(wrap_torch_model(model, repulsive_core))
    state.rng = _derive_seed(seed, stage, tag, run_index)
    kT0 = float(T_sched[0]) * 8.617330337217213e-05
    md = nvt_langevin_init(state, model, kT=kT0)
    have_p = all(np.abs(a.get_momenta()).sum() > 0 for a in atoms_list)
    if have_p:
        md.momenta = torch.as_tensor(np.concatenate([a.get_momenta() for a in atoms_list]),
                                     dtype=model.dtype, device=model.device)
    guard.check(md)

    def checked_init(state, model, **kwargs):
        state = nvt_langevin_init(state=state, model=model, **kwargs)
        guard.check(state)
        return state

    def checked_step(state, model, **kwargs):
        guard.advance(state)
        state = nvt_langevin_step(state=state, model=model, **kwargs)
        guard.check(state)
        return state

    log(f"[torch-sim] NVT-Langevin: {n} structure(s) in one batch on {model.device}, "
        f"{n_steps} steps x {timestep_fs} fs, T {T_sched[0]:.0f} -> {T_sched[-1]:.0f} K, "
        f"friction {friction}/fs, momenta {'carried over' if have_p else 'sampled'}")
    t0 = time.time(); done = 0
    while done < n_steps:
        block = min(int(interval), n_steps - done)
        T_block = T_sched[done:done + block]
        temp = float(T_block[0]) if np.allclose(T_block, T_block[0]) else T_block.tolist()
        # ts.integrate converts unit-carrying kwargs (gamma, 1/ps -> internal time) only
        # when the integrator is given as an Integrator enum; a custom (init, step) pair
        # receives them raw, which makes the Langevin friction ~100x too strong (the
        # thermostat still reports the right T, but the atoms barely move). Apply the
        # same factors here.
        md = ts.integrate(system=md, model=model, integrator=(checked_init, checked_step),
                          n_steps=block, temperature=temp, timestep=dt_ps,
                          gamma=gamma_ps * _step_unit_factor("gamma"))
        done += block
        if writers is not None:
            frames = guard.check(md)
            for w, a in zip(writers, frames):
                w.write(a, done, timestep_fs)
        # All structures must reach the same output block before stopping.
        # With no writers, the caller restarts this calculation from input.
        stop_if_requested()
    out = guard.check(md)
    dt = time.time() - t0
    log(f"[torch-sim] done in {dt:.1f} s ({1000 * dt / n_steps / max(n, 1):.2f} ms per step per structure); "
        f"T = {np.mean([a.get_temperature() for a in out]):.0f} K")
    return out
