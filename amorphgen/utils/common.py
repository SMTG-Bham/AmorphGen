"""
amorphgen.utils.common
-----------------------
Shared helpers used across all pipeline stages:
cell manipulation, MD dynamics builder, temperature ramps,
logging, trajectory I/O, config merging, and snapshot extraction.

Calculator-related functions are in :mod:`amorphgen.utils.calculators`.
"""

from __future__ import annotations

import os
import copy
import numpy as np
from ase import units
from ase.io import read, write

try:  # ASE >= 3.29
    from ase.md.velocitydistribution import thermalize_momenta
except ImportError:  # ASE 3.25-3.28: the same function, renamed in 3.29
    from ase.md.velocitydistribution import (
        MaxwellBoltzmannDistribution as thermalize_momenta,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Density helper
# ═════════════════════════════════════════════════════════════════════════════

def compute_density_gcm3(atoms) -> float:
    """Compute density of an Atoms object in g/cm3."""
    mass_g = sum(atoms.get_masses()) / 6.022e23
    vol_cm3 = atoms.get_volume() * 1e-24
    return mass_g / vol_cm3


# ═════════════════════════════════════════════════════════════════════════════
# Numerical-divergence guard
# ═════════════════════════════════════════════════════════════════════════════

class DivergenceError(RuntimeError):
    """Invalid state or an MLIP safety limit exceeded during MD or relaxation.

    Almost always a foundation-model MLIP going out-of-distribution in the
    high-temperature liquid regime, or too large a timestep. Raised eagerly
    (see :func:`assert_finite`) so a NaN/Inf never silently propagates into a
    saved structure or trajectory — a wrong-but-plausible result is worse than
    a clear failure.
    """


def assert_finite(atoms, context: str = "", step=None) -> None:
    """Raise :class:`DivergenceError` if the current energy/forces are non-finite.

    Reads the energy/forces already computed for this step (the MD integrator
    and the optimiser both evaluate them every step, and ASE caches the result
    until the atoms change), so it adds no calculator call and is cheap enough
    to run every step. ``context`` and ``step`` are woven into the message to
    pinpoint where the divergence happened.

    A calculator that *raises* (rather than returning NaN) is left alone — that
    is a different failure and must surface on its own, not be masked here.
    """
    try:
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
    except Exception:
        return

    bad = []
    if not np.isfinite(energy):
        bad.append("potential energy")
    if forces is not None and not np.isfinite(forces).all():
        bad.append("forces")
    if not bad:
        return

    where = f" at step {step}" if step is not None else ""
    during = f" during {context}" if context else ""
    raise DivergenceError(
        f"Non-finite {' and '.join(bad)}{where}{during} — the calculation has "
        f"diverged. Most often the MLIP is out-of-distribution in the "
        f"high-temperature liquid regime, or the timestep is too large.\n"
        f"  Remedies: lower the melt temperature / heating-rate / cooling-rate, "
        f"reduce the timestep, or use --random-gen followed by a low-temperature "
        f"anneal instead of a full high-T melt-quench (universal MLIPs are "
        f"unreliable in the high-T liquid regime)."
    )


def resolve_device(device: str) -> str:
    """Resolve ``device="auto"`` in priority order: CUDA, MPS, then CPU.

    Torch is an *optional* dependency (pulled in by the MLIP extras), so a
    torch-free install — random generation, analysis, or classical-potential
    pipelines — resolves ``auto`` to ``"cpu"`` instead of crashing on the
    import. Any explicit device string is passed through unchanged.
    """
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ═════════════════════════════════════════════════════════════════════════════
# Cell helpers
# ═════════════════════════════════════════════════════════════════════════════

def make_cubic(atoms):
    """Reshape the cell to a cube of equal volume, rescaling atom positions."""
    vol = atoms.get_volume()
    L = vol ** (1.0 / 3.0)
    old_cell = atoms.get_cell()
    new_cell = np.eye(3) * L
    # Scale fractional coordinates
    frac = atoms.get_scaled_positions()
    atoms.set_cell(new_cell, scale_atoms=False)
    atoms.set_scaled_positions(frac)
    atoms.wrap()
    return atoms


def cubic_cell_filter(atoms):
    """Cell filter for ``cell_filter="cubic"``: volume relaxes, shape stays.

    ``FrechetCellFilter`` with hydrostatic strain, in place of the
    ``ExpCellFilter`` that ASE deprecated in 3.23. Under hydrostatic strain
    the two return the same forces; ``exp_cell_factor=1`` keeps
    ExpCellFilter's scale for the cell rows (the virial, ``|P| V``), which
    the optimisation loops' ``max|force| < fmax`` test includes. Frechet's
    default divides them by the number of atoms, which loosens the pressure
    criterion by that factor, to ~0.1 GPa at fmax = 0.01 eV/A.
    """
    from ase.filters import FrechetCellFilter
    return FrechetCellFilter(atoms, hydrostatic_strain=True, exp_cell_factor=1.0)


# ═════════════════════════════════════════════════════════════════════════════
# MD dynamics builder
# ═════════════════════════════════════════════════════════════════════════════

_VALID_NPT_METHODS = ("berendsen", "mtk", "parrinello-rahman")


def calculator_supports_stress(calc) -> bool:
    """Return True if *calc* advertises a stress tensor.

    Variable-cell operations (NPT barostats, cell-filter optimisation) need
    the stress. The classical pair potentials (Lennard-Jones, Buckingham)
    implement only energy + forces, so this returns False for them.
    """
    props = getattr(calc, "implemented_properties", None) or []
    return "stress" in props


def require_stress(calc, context: str) -> None:
    """Raise a clear error if *calc* cannot provide stress for *context*.

    Prevents an opaque ``PropertyNotImplementedError`` from surfacing deep
    inside ASE when a stress-less calculator is used with a barostat or a
    cell filter.
    """
    if not calculator_supports_stress(calc):
        name = type(calc).__name__ if calc is not None else "the calculator"
        props = getattr(calc, "implemented_properties", []) if calc is not None else []
        raise RuntimeError(
            f"{context} requires a stress tensor, but {name} implements only "
            f"{list(props)}. Either use a stress-capable backend "
            f"(mace / chgnet / sevennet / ace / lammps), or run with a fixed cell when using "
            f"a classical pair potential (lennard-jones / buckingham): pass "
            f"-C none on the CLI, or set cell_filter: none under opt: (or "
            f"random_gen:) in the YAML, and use an NVT ensemble for MD stages."
        )


def build_md_dynamics(atoms, ensemble: str = "NVT", T: float = 300.0,
                      timestep: float = 1.0, friction: float = 0.01,
                      ttime: float = 25.0, pfactor: float | None = None,
                      external_stress: float = 0.0,
                      npt_method: str = "berendsen",
                      taup_factor: float = 10.0,
                      compressibility_GPa: float = 100.0,
                      rng=None,
                      **kwargs):
    """
    Create an NVT or NPT ASE dynamics object.

    Parameters
    ----------
    atoms : ase.Atoms
        Must already have a calculator attached.
    ensemble : str
        ``"NVT"`` or ``"NPT"``.
    T : float
        Temperature in Kelvin.
    timestep : float
        Time step in fs.
    friction : float
        Langevin friction coefficient (for NVT).  The Langevin thermostat
        leaves the centre of mass free (``fixcm=False``); pass ``fixcm``
        in ``kwargs`` to override.
    ttime : float
        Thermostat time constant in fs.  For ``"berendsen"`` it is
        ``taut``; for ``"mtk"`` and ``"parrinello-rahman"`` it is the
        Nose-Hoover-chain time constant (``ttime`` in the ASE API).
    pfactor : float, optional
        Barostat coupling factor for ``"mtk"`` and ``"parrinello-rahman"``.
        If ``None``, defaults to ``(ttime * taup_factor fs)**2 *
        compressibility_GPa GPa``, giving a barostat ``taup_factor``
        times slower than the thermostat (same spirit as the Berendsen
        ``taup``).  Ignored by ``"berendsen"``.
    external_stress : float
        External pressure in GPa (for NPT). For ``"mtk"`` and
        ``"parrinello-rahman"`` this is converted to an isotropic
        stress tensor.
    npt_method : {"berendsen", "mtk", "parrinello-rahman"}
        NPT integrator to use when ``ensemble == "NPT"``.

        * ``"berendsen"`` (default) — weak-coupling Berendsen barostat
          and thermostat (``ase.md.nptberendsen.NPTBerendsen``).
          Robust during 300 K -> 3000 K melt ramps; does **not**
          produce true canonical fluctuations, so heat capacities and
          isothermal compressibilities derived from fluctuations are
          incorrect.  Averages are correct.

        * ``"mtk"`` — Martyna-Tobias-Klein Nose-Hoover-chain NPT
          (``ase.md.nose_hoover_chain.IsotropicMTKNPT``).  Produces
          true canonical fluctuations.  Recommended for the
          equilibration stages (2, 4, 6); may become unstable during
          rapid temperature ramps (stages 3, 5).

        * ``"parrinello-rahman"`` — Nose-Hoover + Parrinello-Rahman
          flexible-cell NPT (``ase.md.npt.NPT``).  Allows the cell
          shape (not just volume) to change; useful for anisotropic
          glasses but requires upper-triangular cell.

        Ignored when ``ensemble == "NVT"``.
    taup_factor : float, default 10.0
        Ratio of barostat coupling time to thermostat coupling time,
        i.e. ``taup = taup_factor * ttime``.  Larger values give a
        slower, more stable barostat — useful for damping cell-volume
        excursions during the 300 K -> 3000 K melt ramp.  Applied to
        the Berendsen ``taup`` and to the MTK / Parrinello-Rahman
        barostat-time defaults.
    compressibility_GPa : float, default 100.0
        Reference isothermal compressibility used by the Berendsen
        barostat as ``1/(compressibility_GPa * GPa)``.  The default
        (100 GPa) is intentionally soft and gives liquid-like
        responsiveness; for stiffer oxides (a-In2O3, a-Ga2O3, a-HfO2,
        bulk modulus ~150-300 GPa) using 200 GPa gives more realistic
        and more stable volume control.  Ignored by ``"mtk"`` and
        ``"parrinello-rahman"``.
    **kwargs
        Extra arguments forwarded to the ASE dynamics class.

    Returns
    -------
    ASE dynamics object
    """
    from ase.md.langevin import Langevin
    from .relaxation import clear_relaxation_metadata

    dt = timestep * units.fs

    if ensemble.upper() == "NVT":
        if rng is not None:
            kwargs["rng"] = rng          # seeded thermostat noise
        # ASE's default fixcm=True pins the centre of mass by projecting it
        # out of the thermostat noise, which does not sample NVT exactly
        # (deprecated in ASE 3.28). Unpinned, the centre of mass diffuses: a
        # rigid translation that leaves the structure unchanged, and that
        # compute_msd subtracts. ASE's suggested FixCom constraint would stay
        # on the atoms, and IsotropicMTKNPT (the stage-4 default) refuses
        # constrained atoms.
        kwargs.setdefault("fixcm", False)
        dyn = Langevin(atoms, timestep=dt, temperature_K=T,
                       friction=friction / units.fs, **kwargs)
        clear_relaxation_metadata(atoms)
        return dyn

    if ensemble.upper() != "NPT":
        raise ValueError(f"Unknown ensemble '{ensemble}'. Use 'NVT' or 'NPT'.")

    # NPT barostats need the stress tensor; fail early and clearly for
    # stress-less calculators (classical LJ / Buckingham) rather than deep
    # inside the ASE integrator.
    require_stress(getattr(atoms, "calc", None), f"NPT ({npt_method}) dynamics")

    method = npt_method.lower()
    if method not in _VALID_NPT_METHODS:
        raise ValueError(
            f"Unknown npt_method '{npt_method}'. "
            f"Choose from: {', '.join(_VALID_NPT_METHODS)}."
        )

    if method == "berendsen":
        # Weak-coupling Berendsen — more stable than Nose-Hoover for
        # the 300 K -> 3000 K melt-quench ramp; this is the default.
        from ase.md.nptberendsen import NPTBerendsen
        dyn = NPTBerendsen(
            atoms,
            timestep=dt,
            temperature_K=T,
            taut=ttime * units.fs,
            pressure_au=external_stress * units.GPa,
            taup=ttime * taup_factor * units.fs,
            compressibility_au=1.0 / (compressibility_GPa * units.GPa),
            **kwargs,
        )
    elif method == "mtk":
        # Martyna-Tobias-Klein Nose-Hoover-chain NPT (isotropic cell).
        # True canonical fluctuations; recommended for equilibration
        # stages, can be unstable in rapid temperature ramps.
        from ase.md.nose_hoover_chain import IsotropicMTKNPT
        if pfactor is None:
            pfactor = (ttime * taup_factor * units.fs) ** 2 * compressibility_GPa * units.GPa
        dyn = IsotropicMTKNPT(
            atoms,
            timestep=dt,
            temperature_K=T,
            pressure_au=external_stress * units.GPa,
            tdamp=ttime * units.fs,
            pdamp=ttime * taup_factor * units.fs,
            **kwargs,
        )
    else:  # parrinello-rahman
        # Nose-Hoover + Parrinello-Rahman flexible-cell NPT
        # (Melchionna integrator).  Requires an upper-triangular
        # cell; ASE will raise if not.
        try:
            from ase.md.melchionna import MelchionnaNPT as _NPT
        except ImportError:  # pragma: no cover — older ASE
            from ase.md.npt import NPT as _NPT
        if pfactor is None:
            pfactor = (ttime * taup_factor * units.fs) ** 2 * compressibility_GPa * units.GPa
        dyn = _NPT(
            atoms,
            timestep=dt,
            temperature_K=T,
            externalstress=external_stress * units.GPa,
            ttime=ttime * units.fs,
            pfactor=pfactor,
            **kwargs,
        )
    clear_relaxation_metadata(atoms)
    return dyn


# ═════════════════════════════════════════════════════════════════════════════
# Temperature ramp
# ═════════════════════════════════════════════════════════════════════════════

def parse_index_spec(spec, n_total: int | None = None) -> set[int]:
    """``"80-90"``, ``"0,5,7-9"`` or a sequence of ints -> set of indices.

    Ranges are inclusive. ``n_total`` (if given) bounds the result.
    """
    if spec is None:
        return set()
    if not isinstance(spec, str):
        idx = {int(i) for i in spec}
    else:
        idx = set()
        for part in spec.replace(" ", "").split(","):
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                if not (a.isdigit() and b.isdigit()):
                    raise ValueError(f"bad index range '{part}' in '{spec}'")
                a, b = int(a), int(b)
                if b < a:
                    raise ValueError(f"index range '{part}' runs backwards")
                idx.update(range(a, b + 1))
            elif part.isdigit():
                idx.add(int(part))
            else:
                raise ValueError(f"bad index '{part}' in '{spec}'")
    if n_total is not None:
        idx = {i for i in idx if 0 <= i < n_total}
    return idx


def stage_rng(seed, stage: int, run_index: int = 0):
    """Per-stage, per-run NumPy Generator derived from the global ``seed``.

    ``None`` seed -> ``None`` (ASE's default, unseeded, generator). The stream
    depends only on (seed, stage, run_index), so stage 4 of run 7 draws the
    same thermostat noise whatever ran before it or on another machine.
    """
    if seed is None:
        return None
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(stage), int(run_index)]))


# The MD seed index has to separate runs that share a ``seed``. Every source of
# scope gets its own band, so two runs can only land on one seed stream when
# they come from the SAME source with the same local index. The local index is
# the snapshot number, or the position in the loop, and occupies band 0.
_INDEX_STRIDE = 100_000
_INDEX_BAND = 10_000_000_000        # _INDEX_STRIDE ** 2: room for any one source
_INDEX_SOURCES = ("local", "batch", "slurm", "pipeline", "pipeline-slurm")


def scoped_run_index(local: int, scope=None, source: str = "local") -> int:
    """Seed index for one MD run: a local identity inside a per-source band.

    ``local`` is the run's own identity (its ``snapshot_NNNN`` number, or its
    position in the loop). ``source`` names where the enclosing scope came
    from, and ``scope`` is that scope's number:

    ``"local"``           no enclosing scope; the index is just ``local``
    ``"batch"``           an explicit ``--run-index`` on a batch / ensemble run
    ``"slurm"``           ``SLURM_ARRAY_TASK_ID`` on a batch / ensemble run
    ``"pipeline"``        an explicit ``--run-index`` on the single-structure pipeline
    ``"pipeline-slurm"``  ``SLURM_ARRAY_TASK_ID`` on the single-structure pipeline

    Two runs therefore share a seed stream only when they come from the same
    source with the same scope and the same local identity. Out-of-range values
    are refused rather than wrapped: folding ``snapshot_100003`` onto
    ``snapshot_0003``, or letting ``--run-index 100000`` spill into the next
    band, would silently put two runs on one stream.
    """
    if source not in _INDEX_SOURCES:
        raise ValueError(f"unknown run-index source {source!r}; "
                         f"expected one of {_INDEX_SOURCES}")
    local = int(local)
    if not 0 <= local < _INDEX_STRIDE:
        raise ValueError(
            f"run index {local} is outside 0-{_INDEX_STRIDE - 1}: the seed "
            f"index bands would overlap. Renumber the snapshots.")
    if scope is None:
        return local
    if not 0 <= int(scope) < _INDEX_STRIDE:
        raise ValueError(
            f"{source} run-index scope {scope} is outside "
            f"0-{_INDEX_STRIDE - 1}: the seed index bands would overlap.")
    return (_INDEX_SOURCES.index(source) * _INDEX_BAND
            + int(scope) * _INDEX_STRIDE + local)


def run_index_from_cwd() -> int:
    """Index of a ``run_NNNN`` working directory (batch / ensemble modes).

    Outside such a directory (a single-snapshot run writes straight into the
    work dir) the SLURM array task id is used when present, so array jobs
    sharing one ``--seed`` still draw different velocities and noise; else 0.
    """
    import re
    # fullmatch, so a directory called "myrun_2" or "run_2_old" is not mistaken
    # for a run directory; banded as "pipeline" because only the single-structure
    # path reaches here (batch_quench hands its index over under seed_index)
    m = re.fullmatch(r"run_(\d+)", os.path.basename(os.getcwd()))
    if m:
        return scoped_run_index(0, int(m.group(1)), "pipeline")
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    return (scoped_run_index(0, int(task), "pipeline-slurm")
            if task and task.isdigit() else 0)


def run_index_for(cfg: dict) -> int:
    """Run index for the MD seed stream: an explicit ``run_index`` in the
    config (set by batch_quench per run, or ``--run-index``) beats the
    working-directory / SLURM inference."""
    # batch_quench has already banded its index and stores it under its own
    # key. Inferring "already banded" from the magnitude instead would band a
    # local index (a snapshot number) a second time, putting a plain batch run
    # on the same stream as a --run-index job.
    if cfg and cfg.get("seed_index") is not None:
        return int(cfg["seed_index"])
    ri = cfg.get("run_index") if cfg else None
    if ri is None:
        return run_index_from_cwd()
    # a bare --run-index reaching a stage directly is the single-structure
    # pipeline: its own band, so it cannot collide with a batch run that the
    # user happened to label with the same number
    return scoped_run_index(0, int(ri), "pipeline")


# Temperature each MD stage starts at and ends at, by config section.
_STAGE_TEMPERATURE_KEYS = {
    2: ("eq_premelt", "T", "T"),
    3: ("melt", "T_start", "T_end"),
    4: ("eq_high", "T", "T"),
    5: ("quench", "T_start", "T_end"),
    6: ("eq_low", "T", "T"),
}
STAGE_TEMPERATURE_TOL = 1.0   # K


def stage_temperature_jumps(cfg: dict, stages, tol: float = STAGE_TEMPERATURE_TOL) -> list:
    """Temperature jumps between consecutive MD stages of *stages*.

    *cfg* is the merged configuration. Each MD stage that runs is compared
    with the next one that runs: the temperature the first ends at against
    the temperature the second starts at. Returns one
    ``(stage, key, T, next_stage, next_key, next_T)`` tuple for every pair
    that differs by more than *tol* kelvin. The optimisation stages (1, 7)
    have no temperature and are skipped, as is a stage whose temperature
    is not a number.
    """
    ends = []
    for stage in sorted(set(stages or [])):
        if stage not in _STAGE_TEMPERATURE_KEYS:
            continue
        section, first, last = _STAGE_TEMPERATURE_KEYS[stage]
        block = cfg.get(section)
        if not isinstance(block, dict):
            continue
        t_in, t_out = block.get(first), block.get(last)
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool)
                   for t in (t_in, t_out)):
            continue
        ends.append((stage, f"{section}.{first}", float(t_in),
                     f"{section}.{last}", float(t_out)))
    jumps = []
    for (s1, _, _, k_out, t_out), (s2, k_in, t_in, _, _) in zip(ends, ends[1:]):
        if abs(t_out - t_in) > tol:
            jumps.append((s1, k_out, t_out, s2, k_in, t_in))
    return jumps


def stage_temperature_warning(cfg: dict, stages, tol: float = STAGE_TEMPERATURE_TOL) -> str | None:
    """Warning text for :func:`stage_temperature_jumps`, or None if the stages join up."""
    jumps = stage_temperature_jumps(cfg, stages, tol)
    if not jumps:
        return None
    lines = [f"    stage {s1} ends at {t1:g} K ({k1}), stage {s2} starts at {t2:g} K ({k2})"
             for s1, k1, t1, s2, k2, t2 in jumps]
    return (
        "Warning: the temperature jumps between consecutive MD stages.\n"
        + "\n".join(lines) + "\n"
        "  The thermostat is then set to the new temperature in one step. If this\n"
        "  is not intended, make the temperatures of these stages match."
    )


def resolve_ramp(T_start: float, T_end: float, T_step: float) -> list[float]:
    """
    Generate the list of temperatures for a ramp from ``T_start`` to ``T_end``.

    The ramp direction is taken from the endpoints, so only the *magnitude*
    of ``T_step`` matters — a mis-signed step (e.g. a positive step for a
    cooling ramp) can no longer produce an empty list or an infinite loop.
    Float steps are supported. ``T_end`` is always the final entry, even when
    the span is not an integer multiple of the step, and the ramp never
    overshoots past ``T_end``. ``T_start`` itself is NOT in the list: the
    system already sits at ``T_start`` when the ramp begins, so the segments
    are the *targets* T_start+step, T_start+2*step, ..., T_end. With
    ``steps_per_T`` MD steps per segment the realised rate then equals the
    configured one (an extra segment at T_start used to lower it by
    n/(n+1)).

    Raises
    ------
    ValueError
        If ``T_step`` has zero magnitude.
    """
    T_start = float(T_start)
    T_end = float(T_end)
    step = abs(float(T_step))
    if step == 0:
        raise ValueError("T_step magnitude cannot be zero.")

    span = abs(T_end - T_start)
    # Number of full steps that fit strictly inside the span (the -1e-9 keeps
    # an exactly-divisible span from emitting a duplicate endpoint below).
    n = int(np.ceil(span / step - 1e-9))
    sign = 1.0 if T_end >= T_start else -1.0

    temps = [round(T_start + sign * step * k, 2) for k in range(1, n)]
    temps.append(round(T_end, 2))
    # Near-divisible spans can round the last interior point onto T_end.
    if len(temps) >= 2 and abs(temps[-1] - temps[-2]) < 1e-9:
        temps.pop(-2)
    return temps


def resolve_ramp_schedule(T_start, T_end, T_step, *, timestep_fs, rate=None,
                          steps_per_T=1000):
    """Return temperature targets and segment steps for ASE or torch-sim.

    A rate in K/ps overrides the configured segment length. Its sign is
    irrelevant; the endpoints determine direction. Keep the established
    nearest-integer rounding and minimum of one MD step per segment.
    """
    if rate is not None:
        rate = abs(float(rate))
        if rate == 0:
            raise ValueError("rate (K/ps) must be non-zero")
        steps_per_T = max(1, int(round(abs(T_step) / (rate * timestep_fs / 1000))))
    return resolve_ramp(T_start, T_end, T_step), steps_per_T


# ═════════════════════════════════════════════════════════════════════════════
# Trajectory formats
# ═════════════════════════════════════════════════════════════════════════════

# Only formats that store cell, pbc AND momenta (needed for frame-level
# resume) and that ASE can both write and read.  "xyz" is accepted as an
# alias of extxyz; lammps-dump is read-only in ASE and was removed.
TRAJ_FORMATS = {"extxyz", "traj"}
_TRAJ_ALIASES = {"xyz": "extxyz"}


# ═════════════════════════════════════════════════════════════════════════════
# MD Logger
# ═════════════════════════════════════════════════════════════════════════════

MD_LOG_HEADER = (f"{'Step':>8}  {'Time_ps':>10}  {'T_K':>8}  {'Epot_eV':>12}  "
                 f"{'Ekin_eV':>12}  {'Etot_eV':>12}  {'Vol_A3':>10}  "
                 f"{'P_GPa':>12}  {'density_g_cm3':>14}")


def compute_pressure_GPa(atoms) -> float:
    """Hydrostatic pressure including kinetic stress, positive in compression.

    Calculators without a stress implementation can still run fixed-cell MD;
    record their unavailable pressure as NaN instead of failing the run.
    """
    from ase.calculators.calculator import PropertyNotImplementedError

    if atoms.calc is None:
        return float("nan")
    try:
        stress = atoms.get_stress(include_ideal_gas=True)
    except PropertyNotImplementedError:
        return float("nan")
    return float(-np.mean(stress[:3]) / units.GPa)


def open_md_log(logfile, mode="w"):
    """Open an MD table and label its columns, including resumed legacy logs."""
    needs_header = mode != "a" or not os.path.exists(logfile)
    if not needs_header:
        with open(logfile) as existing:
            needs_header = existing.readline().strip() != MD_LOG_HEADER.strip()
    fh = open(logfile, mode)
    if needs_header:
        fh.write(MD_LOG_HEADER + "\n")
        fh.write("-" * len(MD_LOG_HEADER) + "\n")
        fh.flush()
    return fh


def format_md_log_row(step, time_ps, temperature, epot, ekin, volume,
                      pressure=float("nan"), density=float("nan")):
    """Format MD time (ps), energies (eV), pressure (GPa), density (g/cm³)."""
    return (f"{step:8d}  {time_ps:10.4f}  {temperature:8.1f}  "
            f"{epot:12.4f}  {ekin:12.4f}  {epot + ekin:12.4f}  {volume:10.2f}  "
            f"{pressure:12.6f}  {density:14.6f}")


class MDLogger:
    """
    Per-step MD logger that writes to both a file and stdout.

    Logs step number, time (ps), temperature (K), potential energy (eV),
    kinetic energy (eV), total energy (eV), volume (Å³), pressure (GPa),
    and density (g/cm³). Pressure includes the kinetic contribution.
    """

    def __init__(self, logfile: str, mode: str = "w", step_offset: int = 0):
        self.step_offset = int(step_offset)
        self._fh = open_md_log(logfile, mode)

    def log(self, dyn, atoms):
        step = dyn.nsteps + self.step_offset
        t_ps = (dyn.get_time() + self.step_offset * dyn.dt) / units.fs / 1000.0
        T = atoms.get_temperature()
        epot = atoms.get_potential_energy()
        ekin = atoms.get_kinetic_energy()
        vol = atoms.get_volume()
        line = format_md_log_row(step, t_ps, T, epot, ekin, vol,
                                 compute_pressure_GPa(atoms),
                                 compute_density_gcm3(atoms))
        self._fh.write(line + "\n")
        self._fh.flush()
        print(line)

    def close(self):
        self._fh.close()


# ═════════════════════════════════════════════════════════════════════════════
# Trajectory writer
# ═════════════════════════════════════════════════════════════════════════════

class TrajectoryWriter:
    """
    Unified trajectory output supporting multiple formats.

    Wraps ASE's write() for extxyz/xyz/lammps-dump and ASE's Trajectory
    for .traj binary format.
    """

    def __init__(self, filename: str, fmt: str = "extxyz",
                 append: bool = False):
        self.filename = filename
        self.fmt = fmt.lower()
        self.fmt = _TRAJ_ALIASES.get(self.fmt, self.fmt)
        if self.fmt not in TRAJ_FORMATS:
            raise ValueError(
                f"Unknown trajectory format '{fmt}'. "
                f"Choose from: {', '.join(sorted(TRAJ_FORMATS))}"
            )
        self._traj = None
        if self.fmt == "traj":
            from ase.io.trajectory import Trajectory
            self._traj = Trajectory(filename, "a" if append else "w")
        elif not append and os.path.exists(filename):
            # File formats write with append=True per frame, so a fresh run
            # must truncate any stale trajectory from a previous attempt —
            # otherwise frames accumulate across reruns and frame-level
            # resume (read_md_checkpoint) miscounts the elapsed steps.
            os.remove(filename)

    def write(self, atoms=None):
        if self._traj is not None:
            self._traj.write(atoms)
        else:
            write(self.filename, atoms, format=self.fmt, append=True)

    def close(self):
        if self._traj is not None:
            self._traj.close()


# ═════════════════════════════════════════════════════════════════════════════
# Attach logger + trajectory to dynamics
# ═════════════════════════════════════════════════════════════════════════════

# Trajectory/log write interval (MD steps). ONE constant shared by
# attach_outputs and read_md_checkpoint: the frame-level-resume arithmetic
# ((n_frames - 1) * interval == elapsed steps) is only correct when the
# writer and the reader agree on this value — never change one without the
# other.
TRAJ_LOG_INTERVAL = 100


def attach_outputs(dyn, atoms, logfile: str, trajfile: str,
                   fmt: str = "extxyz", interval: int = TRAJ_LOG_INTERVAL,
                   append: bool = False, step_offset: int = 0, safety=None):
    """
    Attach an MDLogger and TrajectoryWriter to *dyn*.

    Parameters
    ----------
    append : bool
        Continue existing log/trajectory files instead of truncating them
        (frame-level resume). The step-0 observer call of the resumed run is
        suppressed so the resume point is not written twice — the trajectory
        stays one-frame-per-``interval``-steps, which is what
        :func:`read_md_checkpoint` relies on to count elapsed steps.

    Returns (logger, traj_writer) so they can be closed later.
    """
    from .safety import SafetyMonitor
    from .preemption import stop_if_requested
    stop_if_requested()
    stage_label = os.path.splitext(os.path.basename(trajfile))[0]
    monitor = SafetyMonitor(safety, context=f"MD stage '{stage_label}'")
    monitor.check_geometry(atoms, step=step_offset)
    logger = MDLogger(logfile, mode="a" if append else "w", step_offset=step_offset)
    traj = TrajectoryWriter(trajfile, fmt=fmt, append=append)

    state = {"skip": append}   # skip the duplicate step-0 write on resume

    # Guard first, on every step, independently of the output interval.
    def _finite_guard():
        monitor.check(atoms, step=getattr(dyn, "nsteps", 0) + step_offset)

    dyn.attach(_finite_guard, interval=1)

    def _observe():
        if state["skip"]:
            state["skip"] = False
            stop_if_requested()
            return
        logger.log(dyn, atoms)
        # Write a wrapped COPY: wrapping the live atoms between run()
        # segments makes ASE's NPT (parrinello-rahman) integrator refuse
        # to continue ("modified the atoms"), and it is not needed for
        # the integration.  Energies/forces are carried over so the
        # trajectory frames stay self-contained.
        img = atoms.copy()
        img.wrap()
        calc = getattr(atoms, "calc", None)
        if calc is not None and getattr(calc, "results", None):
            from ase.calculators.singlepoint import SinglePointCalculator
            res = {k: calc.results[k] for k in ("energy", "forces", "stress")
                   if k in calc.results}
            if res:
                img.calc = SinglePointCalculator(img, **res)
        traj.write(img)
        # Keep the regular frame spacing used by read_md_checkpoint. Raising
        # here runs each stage's finally block, closing both output streams.
        stop_if_requested()

    dyn.attach(_observe, interval=interval)

    return logger, traj


def read_md_checkpoint(trajfile: str, interval: int = TRAJ_LOG_INTERVAL):
    """Last complete frame of an MD trajectory and the MD steps it represents.

    The returned frame carries the MD momenta (extxyz stores them), so the
    stage can continue from it. A trajectory whose LAST frame was torn by a
    walltime kill is truncated to its complete frames (which are kept) rather
    than discarded whole.

    Returns ``None`` when the file is missing, empty or unreadable.
    """
    if not (trajfile and os.path.isfile(trajfile)):
        return None
    try:
        frames = read(trajfile, index=":")
    except Exception:
        from ase.io import iread
        frames = []
        try:
            for fr in iread(trajfile, index=":"):
                frames.append(fr)
        except Exception:
            pass
        if not frames:
            return None
        import warnings
        warnings.warn(f"{trajfile}: last frame is incomplete (interrupted "
                      f"write); keeping the {len(frames)} complete frame(s).")
        # Rewrite in the format the file actually has. A ``traj_format: traj``
        # run keeps the default ``*_traj.xyz`` name, and ASE would otherwise
        # pick the format from the extension and turn the binary trajectory
        # into extxyz, which the resumed stage cannot append to.
        try:
            with open(trajfile, "rb") as fh:
                fmt = "traj" if fh.read(8) == b"- of Ulm" else "extxyz"
            write(trajfile, frames, format=fmt)
        except Exception:
            pass
    if len(frames) < 2:      # frame 0 is the starting structure: nothing done
        return None
    return frames[-1], (len(frames) - 1) * interval


def resume_md_stage(trajfile: str, resume, stage_label: str,
                    legacy_trajfile: str | None = None):
    """Shared frame-level-resume entry point for the MD stages (2-6).

    Returns ``(checkpoint_atoms_or_None, elapsed_steps)``. Holds the resume
    invariants in ONE place (see also :func:`needs_velocity_init` and
    :func:`ramp_resume_position`) so the three stage modules cannot drift.
    ``legacy_trajfile`` lets ramp stages pick up a trajectory written under
    the pre-rename default name by an older AmorphGen version.
    """
    if not resume:
        return None, 0
    ck = read_md_checkpoint(trajfile)
    if ck is None and legacy_trajfile is not None:
        ck = read_md_checkpoint(legacy_trajfile)
        if ck is not None:
            print(f"[Stage {stage_label}] Using legacy trajectory "
                  f"{legacy_trajfile} for resume")
    if ck is None:
        return None, 0
    atoms, elapsed = ck
    print(f"[Stage {stage_label}] Frame-level resume: {elapsed} steps "
          f"already completed")
    return atoms, elapsed


def needs_velocity_init(atoms, elapsed: int) -> bool:
    """Should the stage (re)draw Maxwell-Boltzmann velocities?

    Fresh runs always do. Resumed runs keep the checkpoint's momenta —
    unless the frame carries none (all-zero momenta cannot occur mid-MD, so
    zeros mean the trajectory format dropped them) and re-initialisation is
    the only option.
    """
    momenta = atoms.get_momenta()
    if not np.isfinite(momenta).all():
        raise DivergenceError(
            "Non-finite momenta in the MD input/checkpoint — the calculation "
            "has diverged. Restart from a valid structure and reduce the timestep."
        )
    if not elapsed:
        return True
    return not np.abs(momenta).sum() > 0


def ramp_resume_position(elapsed: int, steps_per_T: int, n_temps: int):
    """Position in a temperature ramp after *elapsed* completed steps.

    Returns ``(k0, offset)``: ``k0`` full segments are done and ``offset``
    steps of segment ``k0`` — the caller skips segments ``< k0`` and runs
    ``steps_per_T - offset`` for segment ``k0``. When ``elapsed`` equals the
    ramp total, ``k0 == n_temps`` and the loop runs nothing: the stage
    output is then written from the checkpoint frame, which can lag the true
    final state by up to ``TRAJ_LOG_INTERVAL - 1`` steps (the frames between
    write intervals are not recoverable) — physically negligible for
    equilibrium MD, but a resumed run is not byte-identical to an
    uninterrupted one.
    """
    return divmod(min(elapsed, steps_per_T * n_temps), steps_per_T)


# ═════════════════════════════════════════════════════════════════════════════
# Config merging
# ═════════════════════════════════════════════════════════════════════════════

def set_md_temperature(dyn, T: float) -> None:
    """Change the target temperature of a running ASE dynamics object.

    Langevin, NPTBerendsen and the Melchionna/NPT integrators expose
    ``set_temperature``; ``IsotropicMTKNPT`` (npt_method "mtk") does not,
    so its thermostat and barostat kT are updated directly.  Used by the
    heating and cooling ramps.
    """
    if hasattr(dyn, "set_temperature"):
        dyn.set_temperature(temperature_K=T)
        return
    kT = T * units.kB
    hit = False
    for obj in (dyn, getattr(dyn, "_thermostat", None), getattr(dyn, "_barostat", None)):
        if obj is None:
            continue
        if hasattr(obj, "_kT"):
            obj._kT = kT; hit = True
        if hasattr(obj, "_temperature_K"):
            obj._temperature_K = T; hit = True
    if not hit:
        raise AttributeError(
            f"{type(dyn).__name__} has no set_temperature and no known "
            f"temperature attribute; cannot ramp its temperature.")


def merge_config(defaults: dict, overrides: dict | None) -> dict:
    """Deep-merge *overrides* into a copy of *defaults*."""
    cfg = copy.deepcopy(defaults)
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = merge_config(cfg[k], v)
            else:
                cfg[k] = v
    return cfg


def stage_file(name: str, work_dir=None) -> str:
    """Path a stage runner writes its file ``name`` to.

    Relative names stay in the current directory, which is the run's work
    dir once MeltQuenchPipeline or batch_quench has changed into it. A stage
    called on its own is given ``work_dir`` instead: ``name`` goes inside it
    (created if missing), unless ``name`` is absolute.
    """
    if work_dir is None:
        return name
    os.makedirs(work_dir, exist_ok=True)
    return os.path.join(work_dir, name)


def select_frame_indices(n_frames, n_requested, select="uniform", burn_in_frames=0):
    """Select uniform or trailing indices without calculating diagnostics.

    Entry points retain responsibility for validating their arguments and
    reporting requested counts larger than the available trajectory tail.
    """
    if select == "uniform":
        return np.linspace(burn_in_frames, n_frames - 1,
                           min(n_requested, n_frames - burn_in_frames), dtype=int).tolist()
    if select == "last":
        return list(range(max(burn_in_frames, n_frames - n_requested), n_frames))
    raise ValueError(f"Unknown selection strategy '{select}'.")


# ═════════════════════════════════════════════════════════════════════════════
# Snapshot extraction
# ═════════════════════════════════════════════════════════════════════════════

from .structure_io import SNAPSHOT_FORMATS

# Retain the private compatibility mapping's original (extension, format) order.
_SNAPSHOT_FORMAT_MAP = {key: (ext, fmt) for key, (fmt, ext) in SNAPSHOT_FORMATS.items()}


def extract_snapshots(traj_file: str, n_snapshots: int = 20,
                      select: str = "uniform",
                      output_dir: str = "snapshots",
                      burn_in_frames: int | None = None,
                      output_format: str = "extxyz", *,
                      timestep_fs: float = 0.5,
                      frame_stride: int = TRAJ_LOG_INTERVAL,
                      decorrelation_distance: float | None = None,
                      report_path: str | None = None,
                      resume: bool = False) -> list[str]:
    """
    Extract snapshot frames from a trajectory file.

    Parameters
    ----------
    traj_file : str
        Path to the trajectory file.
    n_snapshots : int
        Number of snapshots to extract.
    select : str
        Selection strategy: ``"uniform"`` (evenly spaced), ``"last"``
        (final *n* frames), or ``"decorrelated"`` (autocorrelation and
        species diffusion determine the minimum spacing).
    output_dir : str
        Directory for output files.
    burn_in_frames : int or None
        Number of leading frames to skip before sampling.  Useful for
        discarding the equilibration period at the start of an MD
        trajectory.  Sampling indices run over the closed interval
        ``[burn_in_frames, n_frames - 1]``.  Raises ``ValueError`` if
        ``burn_in_frames >= n_frames``.
        ``None`` uses automatic burn-in for decorrelated selection and zero
        for uniform/last selection.
    output_format : str, default ``"extxyz"``
        Output file format.  Accepted values: ``"extxyz"``, ``"xyz"``
        (both write extended XYZ with a ``.xyz`` extension), ``"vasp"``
        (POSCAR-style), ``"cif"``, ``"traj"``.
    timestep_fs, frame_stride : float, int
        Integration timestep and saved-frame stride for time diagnostics.
    decorrelation_distance : float or None
        Length scale in Angstrom for the species displacement correlation
        proxy; inferred from nearest neighbours when omitted.
    report_path : str or None
        JSON report filename, with a sibling ``.txt`` summary. Decorrelated
        extraction defaults to ``output_dir/snapshot_sampling.json``.
    resume : bool
        Protect correspondence with existing downstream runs by comparing
        saved selection settings, indices and source-frame fingerprints
        before writing. Enable this when resuming existing quenches.

    Returns
    -------
    list of str
        Paths to extracted snapshot files.
    """
    frames = read(traj_file, index=":")
    n_frames = len(frames)

    if output_format not in _SNAPSHOT_FORMAT_MAP:
        raise ValueError(
            f"Unknown output_format '{output_format}'. "
            f"Choose from: {', '.join(sorted(_SNAPSHOT_FORMAT_MAP))}."
        )
    ext, ase_fmt = _SNAPSHOT_FORMAT_MAP[output_format]

    report = None
    if select == "decorrelated" or report_path is not None:
        from .snapshot_sampling import analyze_snapshot_sampling
        report = analyze_snapshot_sampling(
            frames, n_snapshots=n_snapshots, select=select,
            burn_in_frames=burn_in_frames, timestep_fs=timestep_fs,
            frame_stride=frame_stride,
            decorrelation_distance=decorrelation_distance,
        )
        indices = report["selected_frame_indices"]
        report["selection_settings"] = {
            "select": select, "n_snapshots": n_snapshots,
            "burn_in_frames": burn_in_frames,
            "timestep_fs": timestep_fs, "frame_stride": frame_stride,
            "decorrelation_distance": decorrelation_distance,
            "output_format": output_format,
        }
        report["selected_frame_fingerprints"] = [
            _snapshot_frame_fingerprint(frames[idx]) for idx in indices
        ]
        report_path = os.fspath(report_path or os.path.join(
            output_dir, "snapshot_sampling.json"))
        if not report_path.endswith(".json"):
            report_path += ".json"
        if resume:
            _check_snapshot_resume(report_path, report)
    else:
        burn_in_frames = 0 if burn_in_frames is None else burn_in_frames
        if burn_in_frames < 0:
            raise ValueError(f"burn_in_frames must be >= 0, got {burn_in_frames}.")
        if burn_in_frames >= n_frames:
            raise ValueError(
                f"burn_in_frames ({burn_in_frames}) must be smaller than the "
                f"trajectory length ({n_frames})."
            )
        available = n_frames - burn_in_frames
        if n_snapshots > available:
            print(f"Warning: requested {n_snapshots} snapshots but only "
                  f"{available} frames are available after burn-in. "
                  f"Using all available frames.")
            n_snapshots = available
        indices = select_frame_indices(n_frames, n_snapshots, select, burn_in_frames)

    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for i, idx in enumerate(indices):
        fname = os.path.join(output_dir,
                             f"snapshot_{i:04d}_frame{idx:05d}{ext}")
        write(fname, frames[idx], format=ase_fmt)
        paths.append(fname)

    if report is not None:
        report["snapshot_files"] = paths
        _write_snapshot_report(report_path, report)
    print(f"Extracted {len(paths)} snapshots → {output_dir}/")
    return paths


def _snapshot_frame_fingerprint(atoms) -> str:
    """Fingerprint saved frame content without calculating any properties."""
    import hashlib
    import json

    digest = hashlib.sha256()
    arrays = dict(atoms.arrays, cell=np.asarray(atoms.cell), pbc=atoms.pbc)
    for name, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        digest.update(name.encode())
        digest.update(str((value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    metadata = {"info": atoms.info,
                "results": getattr(atoms.calc, "results", {})}
    digest.update(json.dumps(
        metadata, sort_keys=True,
        default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value),
    ).encode())
    return digest.hexdigest()


def _check_snapshot_resume(report_path, report):
    """Do not pair a changed high-temperature source with an old quench."""
    import json

    if not os.path.isfile(report_path):
        if report["method"] == "decorrelated":
            raise ValueError(
                "Cannot resume existing quenches with adaptive snapshot selection: "
                f"{report_path} is missing. Use a new output directory, or explicitly "
                "restore the original --select uniform/last and burn-in settings."
            )
        return
    try:
        with open(report_path) as handle:
            previous = json.load(handle)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot validate snapshot selection for resume: {report_path}") from error
    keys = ("selection_settings", "trajectory_frames", "selected_frame_indices",
            "selected_frame_fingerprints")
    if any(previous.get(key) != report[key] for key in keys):
        raise ValueError(
            "Snapshot selection or source frames changed since the existing quenches. "
            "Use the original trajectory and selection settings, or a new output directory."
        )


def _write_snapshot_report(report_path, report):
    """Persist machine-readable diagnostics and a concise human summary."""
    import json
    from pathlib import Path

    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    spacing = report["spacing_ps"]
    spacing_text = "unresolved" if spacing is None else f"{spacing:.6g} ps"
    summary = (
        f"Snapshot sampling: {report['method']} ({report['status']})\n"
        f"Saved-frame interval: {report['frame_interval_ps']:.6g} ps\n"
        f"Burn-in: {report['burn_in_frames']} frames "
        f"({report['burn_in_frames'] * report['frame_interval_ps']:.6g} ps)\n"
        f"Recommended spacing: {spacing_text}\n"
        f"Selected snapshots: {len(report['selected_frame_indices'])} / "
        f"{report['requested_snapshots']} requested\n"
        "Effective independent snapshots (estimate): "
        f"{report['effective_independent_snapshots']:.3g}\n"
        f"Source frame indices: {report['selected_frame_indices']}\n"
    )
    distance = report["decorrelation_distance_angstrom"]
    summary += ("Diffusion distance: "
                + ("unavailable" if distance is None else f"{distance:.6g} Angstrom")
                + f" ({report['distance_method']})\n")
    for name, values in report["autocorrelation"].items():
        summary += f"Autocorrelation {name}: {values['status']}"
        if "statistical_inefficiency" in values:
            summary += (f", g={values['statistical_inefficiency']:.6g}, "
                        f"integrated time={values['integrated_autocorrelation_time_ps']:.6g} ps, "
                        f"decay lag={values['decay_lag_frames']} frames")
        summary += "\n"
    for name, values in report["diffusion"].items():
        coefficient = values["diffusion_coefficient_cm2_s"]
        coefficient_text = "unavailable" if coefficient is None else f"{coefficient:.6g} cm^2/s"
        summary += (f"Diffusion {name}: {values['status']}, "
                    f"decay lag={values['decorrelation_lag_frames']} frames, "
                    f"D={coefficient_text}\n")
    summary += "".join(f"Warning: {warning}\n" for warning in report["warnings"])
    summary += "".join(f"Limitation: {limitation}\n" for limitation in report["limitations"])
    path.with_suffix(".txt").write_text(summary)
    print(summary, end="")
