# Changelog

## Unreleased

### Added

- A warning is printed when consecutive MD stages do not meet at the same
  temperature, for example a hold at 3000 K followed by a quench that starts
  at 2000 K. It names the two stages and the settings. The run goes on, since
  a jump can be intended. Only the stages that run are compared.

### Fixed

- The `[sevennet]` and `[full]` extras keep PyTorch below 2.16, as `[mace]`,
  `[all]` and `[symmetrix-xl]` already do. SevenNet calls `torch.jit.script`
  on import, so a fresh install with torch 2.16 stopped with "module
  'torch.jit' has no attribute 'script'". `[chgnet]` is unchanged, since
  CHGNet works with torch 2.16.

## v1.2.1 (2026-12-21)

### Added

- A warning is printed before an MD stage runs NPT at 1000 K or above with a
  MACE, CHGNet or SevenNet foundation model, which is what the default
  melt-quench settings do. Foundation potentials can be unreliable for a hot
  liquid under a barostat. The warning names the flags that fix the volume
  (`--melt-ensemble NVT --eq-high-ensemble NVT`). Models loaded from a file
  and classical potentials give no warning. The defaults are unchanged, so
  existing input files give the same results.
- `--hybrid-ensemble --engine torchsim` says when it runs a stage at fixed
  volume that `--engine ase` would run NPT by default, so the same command
  gives different ensembles with the two engines unless the ensemble is set.
- The reference files for `--analyse --reference` are installed with the
  package (`amorphgen/references/`) and can be given by name, for example
  `--reference a-Ga2O3`. `--list-references` prints them with their sources.
  New files for a-TiO2, a-InGaZnO4 and a-As join a-Ga2O3, a-SiO2 and a-GeO2.

### Changed

- The reference files moved from `examples/` into the package. A path such
  as `examples/reference_a_Ga2O3.yaml` still resolves to the installed file.

### Fixed

- The `[mace]`, `[all]` and `[symmetrix-xl]` extras keep PyTorch below 2.16.
  A fresh install took torch 2.16, which removed `torch.jit.script`, and
  importing MACE then stopped with "module 'torch.jit' has no attribute
  'script'", because the e3nn 0.4 series that the MACE foundation models need
  still uses it.
- The `[torchsim]` extra keeps torch-sim below 0.8. A fresh install took
  torch-sim 0.8, which renamed the cell filters and changed the integrator
  functions, so batched relaxation and MD stopped with "'unit' is not a valid
  CellFilter" or "unexpected keyword argument 'dt'".
- The README table of models said that the Buckingham potential uses Wolf
  summation. The default has been Ewald summation since v1.0.0, with Wolf as
  an option.
- The analysis guide listed reference files for a-HfO2 and a-IrO2 that were
  never shipped.

## v1.2.0 (2026-12-13)

### Added

- TurboMACE evaluates exported `.tmace` potentials in ASE simulations and
  batched torch-sim workflows. Select a file with `--model-path` or convert a
  MACE checkpoint with `--accelerator turbomace`.

### Changed

- Releases go to PyPI from GitHub Actions (`publish.yml`) with Trusted
  Publishing when a GitHub release is published, instead of a hand upload
  with an API token; `CONTRIBUTING.md` lists the release steps.

### Fixed

- TurboMACE with `--dtype float64` and `--device auto` on a Mac runs on the
  CPU. It stopped with a traceback when the calculator was built, because
  `auto` had resolved to the Apple GPU, which has no float64.
- Batched MD with `--engine torchsim` works with torch-sim 0.7. It stopped
  with an `ImportError` before the first step, because the friction unit
  factor was read from a table that torch-sim 0.7 removed; it is now read
  from either version. Batched relaxation was not affected.
- `mace-omol` loads the OMOL-0 extra-large checkpoint with its `omol` head.
  It pointed at a medium checkpoint that upstream does not publish.

### Removed

- The MACE names `mace-mp-0b-large`, `mace-mp-0b3-small` and
  `mace-mp-0b3-large`. Upstream publishes no such models, so they never loaded.

## v1.1.0 (2026-12-02)

### Added

- `--accelerator {none,auto,symmetrix-xl}` (YAML: `accelerator.engine`)
  evaluates MACE models with Symmetrix-XL, about 10-25x faster per call on an
  NVIDIA A100:
  - on the ASE engine, and with `--engine torchsim` in one joined call per
    chunk of structures;
  - the model is converted once into a store and checked against MACE for the
    elements of the run and the hardware path (device, `SYMMETRIX_BACKEND`,
    installed Symmetrix packages); a failed check refuses the run and every
    later call; a converted model is read from a read-only store without
    locking it;
  - a MACE head (`model:head` or `head=`) is converted with the model; other
    MACE options (`dispersion=`) are refused by `symmetrix-xl` and run plain
    MACE under `auto`;
  - `auto` uses the accelerator when it is installed and the calculator is
    MACE, and otherwise carries on unchanged; a named accelerator that cannot
    be used is refused before any work;
  - install with `pip install "amorphgen[symmetrix-xl]"` (Linux x86-64) plus
    the Symmetrix-XL GPU package for the card. The default is `none`: nothing
    changes without the package.
- Random placement compiles its candidate loop with Numba when it is installed
  (`pip install "amorphgen[numba]"`): 2-50x faster, same structure per seed.
  Without Numba the Python loop runs as before.

### Changed

- The safety monitor's close-contact check is faster for periodic orthorhombic
  cells (k-d tree search); results are unchanged.

### Fixed

- MACE on Apple-silicon GPUs. PyTorch's MPS backend has no float64 and
  mace-torch computes energies in float64 inside the model, so MACE crashed on
  MPS at any `default_dtype`. With `--device auto` (which picks MPS on a Mac)
  MACE now falls back to the CPU with a warning; an explicit `--device mps`
  with a MACE model is refused before any work. CHGNet and SevenNet still run
  on MPS.
- The vibrations test of a calculator without forces no longer fails when a
  MACE calculator was created earlier in the same process (`--run-mace`).
- Building the package no longer warns that `amorphgen.analysis.data` is
  missing from the packages configuration.
- torch-sim batch quench through the Python API (`run_torchsim`): a partial
  `final_opt` block replaced the whole `opt` block, so `final_opt: {fmax: ...}`
  alone reset the optimiser, step limit and cell filter to their defaults
  (a fixed-cell relax became a cubic cell relax). Stage 7 now merges
  `final_opt` over `opt`, as the ASE engine does (#90, #93).
- torch-sim batch quench resume reused a finished chunk's random stream. A
  chunk's seed came from its position among the unfinished runs, so after
  chunk 0 completed, the resumed chunk 1 drew chunk 0's initial velocities
  and Langevin noise (identical inputs gave identical structures). The seed
  now comes from the number that names the chunk's first run directory, so it
  survives a resume, a changed `batch_size` and a resume given only the
  unfinished inputs. Seeded runs with more than one chunk therefore draw
  different velocities and noise for chunks after the first than v1.0.0
  did (#87).
- `--random-gen`: a typed `-C FrechetCellFilter` or `--dmax-factor 1.5` lost
  to the YAML `random_gen` block (or, for `-C`, to the cubic default) because
  the value equalled the parser default. A typed flag now always wins (#70).
- The legacy `mace_model` key had no effect in `MeltQuenchPipeline`, because
  the default config always supplies `model`. It now selects the model when
  the caller does not also give `model` (#70).
- MACE: `model="mace-mh-1:omat_pbe"` with an explicit `head=` passed the
  whole `mace-mh-1:omat_pbe` name to the model registry, which failed. The
  `:head` suffix is now always split off and the explicit head wins (#70).
- `BuckinghamCalculator` with Ewald Coulomb on a structure without a cell
  raised ASE's "0 lattice vectors" error instead of the advice to use
  `coulomb_method='wolf'`; the check now runs first, before the pair sum (#70).
- `--retry-mode reduce-minsep` softened only same-element floors: a pair of
  two different anions (Cl-O in BiOCl, N-O in an oxynitride, O-S in an
  oxysulfide) kept its full anion-packing floor, although the retry is meant
  to soften every non-bonded pair. Such pairs are now softened too, and the
  `[auto-derive]` line labels them `anion-pack` instead of `covalent`. Bonds
  of a nonmetal cation (P-O, S-O) and the C-H of a-C:H are still kept (#71).
- `plot(rdf_pairs=...)` and the `analysis: rdf_pairs` YAML key matched pairs
  only in alphabetical order, so the documented `Si-O` silently dropped the
  Si-O partial (only the total `g(r)` was written). Pairs now match in either
  order and keep the requested spelling; a pair absent from the structure is
  skipped with a warning. A convergence tolerance on `rdf.O-Si` and an
  `rdf_pairs` entry `Si-O` are now one descriptor, not two (#69).
- `per_structure_summary()` raised `TypeError` on a structure whose
  `info["energy"]` is `None`; that now counts as missing, as in
  `energy_ranking()` (#69).
- `compare_ensembles([])` raised `IndexError`; an empty ensemble list now
  raises a clear `ValueError`. The docstring now says the density panel is
  always written (#69).
- `plot_block_averages` raised `IndexError` with too few frames or a
  non-finite energy; it now draws an "insufficient data" verdict (#69).
- `plot_rdf_time_windows` with fewer frames than windows divided by zero and
  drew all-NaN curves; it now uses one frame per window, and the last window
  keeps the trailing `n_frames % n_windows` frames instead of dropping them.
  With `make_plots=True`, `convergence_report` now labels its RDF windows and
  CN-vs-time points with the supplied `time_ps` (both functions and
  `plot_cn_vs_time` take `time_ps`) (#69).
- Voronoi analysis ignored `pbc`: it imaged every cell vector, so a slab
  with no vacuum (zero-length z vector) gave 6-faced cells, and a duplicated
  atom was counted as a `(0,0,0,0)` polyhedron. Images now follow `pbc` (the
  middle layer of a three-layer fcc(111) slab is a rhombic dodecahedron, as
  in the bulk). A structure with coincident atoms or a zero-length or
  linearly dependent periodic vector is skipped with a warning, and one with
  no bounded cell (a molecule) warns (#72).
- A per-pair cutoff (`{"default": 2.0, "Si-Si": 2.5}`, or `auto,In-O=2.6`)
  on an ensemble of mixed compositions covered only the first frame's pairs,
  so a pair seen only in later frames was treated as not bonded. The table
  now covers the species of every frame; with an `auto` or `auto-rdf` base,
  such a pair takes the automatic cutoff of the first composition that has
  it (#72).
- The `rmax` limit (the automatic value and the warning) used the cell vector
  lengths, which a skewed cell can exceed: cell vectors of 12, 11.7 and 12 Å
  held a 4.1 Å lattice vector, and `g(r)` showed a self-image peak with no
  warning. It is now half the shortest lattice vector of the reduced cell.
  Orthogonal cells are unchanged (#72).
- Direct S(q) on a structure without a 3D cell (a molecule) or with no atoms
  raised a NumPy error; it now raises a `ValueError` naming the structure.
  `compute_vibrational_dos` with a vanishing `sigma` returned `inf` instead of
  raising; cutoff robustness on an empty structure warned under NumPy 1.24;
  the connectivity report of several structures without cation sites left out
  its "SEM/t interval unavailable" line (#72).
- Batch quench resume (`--resume`, both engines) took an existing
  `final_amorphous.xyz` or trajectory as proof the run was done, so a run
  resumed with a changed input, setting or model silently returned the old
  result (a Cu input swapped for Ag still returned Cu). Each run directory now
  keeps a `batch_resume.json` with the input file's hash, the settings of the
  requested stages, the seed and run index, the precision and guards, and the
  model (name and file hash, or the class of a calculator passed in). Every
  run is checked before any starts, and a mismatch stops the resume, naming
  what changed. A run from v1.0.0, which has no record, resumes unchecked
  with a warning (#88).
- Collecting a batch ensemble into an existing `final/` left the files of an
  earlier, larger collection in place, and directory analysis then read them
  (collecting two runs and then one analysed two structures). The collector
  now lists what it writes in `final/collected_files.json` and, on the next
  collection, deletes the files (and relaxation sidecars) it wrote before but
  not this time: a smaller selection, other run indices, another format or
  prefix. Files it did not write are kept, with a warning when they are named
  like its own output (as a collection by v1.0.0 leaves them) (#89).

## v1.0.0 (2026-11-13)

### Added

- EXAFS analysis (`docs/guides/exafs.md`), in three tiers that are kept
  distinct:
  - **Geometric descriptors** (`--exafs`): first-shell coordination,
    distance cumulants and an approximate effective-distance correction,
    with whole-structure bootstrap errors.
  - **Harmonic-fit diagnostic** (`--harmonic-fit`): an estimate of the bias
    a Gaussian first-shell EXAFS fit would show on the ensemble, using a
    bundled FEFF6L backscatter table.
  - **FEFF forward spectra** (`--feff-write`, `--feff-run`, `--feff-collect`;
    `amorphgen.analysis.feff`):
    - absorber-centred clusters from periodic structures, with optional
      parent-cell potential populations;
    - fingerprinted, locked and resumable job trees;
    - parallel local runs, and a guard against FEFF8.5L's silent
      15,000-path truncation;
    - site-then-structure averaging of chi(k) before the transform.
    FEFF itself is not bundled.
- Structures to spectra in one command: `--feff-run` now runs, collects and
  plots. `--feff-absorber` takes several elements (one tree each). New
  options are `--feff-executable`, `--feff-workers` and a repeatable
  `--feff-card KEY=VALUE`, with matching `analysis.*` YAML keys. `--resume`
  keeps finished jobs. The Python equivalent is `feff_pipeline()`.
- EXAFS figures follow the other analysis plots: standalone
  `analysis_<El>_feff_chik` and `_chir` figures saved without pyplot, with
  whole-structure bootstrap bands. A CSV of each is written automatically.
- Tutorial 9, `Tutorials/T9_exafs/`: EXAFS on the Tutorial 8 a-Ga2O3 cells,
  from first-shell cumulants and harmonic-fit bias to `feff_pipeline()`
  spectra and a FEFF convergence check. Sections 1-3 run without FEFF.
  The README gains an EXAFS section and Tutorial 9 entry.

## v1.0.0rc6 (2026-10-20)

### Changed

- Five material classes are renamed so the name describes the structure, not
  the bond: `covalent_oxide` → `network_forming_oxide` (SiO2, GeO2, B2O3),
  `covalent_network_oxide` → `small_cation_oxide` (BeO), `nitride` →
  `large_cation_nitride` (ZrN, HfN, ScN), `group_iv` → `tetrahedral_element`
  (Si, Ge, SiGe, B) and `elemental_semiconductor` → `low_coordinated_element`
  (C, P, As, Sb, S, Se, Te). Radii, packing factors and routing are unchanged;
  only the class names the code reports, for example in the `[auto-derive]` log line,
  are new.

### Added

- `examples/calibration/`: the packing-factor calibration of the density
  estimate, `fit_packing_factors.py` with its table of 108 sourced reference
  densities (`packing_reference_densities.csv`). With the defaults (the 100 rows
  with a verified source, amorphous/crystal ratio 0.80) it gives a leave-one-out
  error of 9.8 % and 11.9 % for the factors in the code.

- `--ring-criterion primitive` (YAML `ring_criterion`, API
  `ring_statistics(criterion="primitive")`): the census of unique primitive
  rings (rings that no path through the network can shorten; Goetzke–Klein,
  Yuan–Cormack), each counted once, reported as rings per network node
  R_C(n) next to the counts, with `nodes_in_ring_fraction`, per-structure
  values and ensemble intervals, a `rings_per_node` CSV column and the plot in
  rings per node. The default criterion, `shortest` (Guttman's rule; `guttman` is
  accepted), is unchanged: the shortest ring through each network edge, as a
  fraction of edges. The two differ where
  a link lies on rings of two sizes (annealed silica peaks at 5 per edge and at
  6 per node). The primitive search is exponential in the depth on dense
  networks, so its default `--ring-max-size` is 8 and the analyser warns above
  that on a close-packed oxide. Validated on β-cristobalite (two 6-rings per
  Si) and α-quartz (one 6-ring and five 8-rings per Si, i.e. six 6-rings and
  forty 8-rings through each Si, the reference count of Yuan and Cormack).

- Tutorial 8, `Tutorials/T8_validation_workflow/`: the analysis of the software
  paper through the Python API on a shipped ensemble (ten relaxed and ten
  annealed 400-atom a-Ga2O3 cells, MACE-MPA-0): partial RDFs, coordination and
  angles with ensemble intervals, the dimer, connectivity and ring reports,
  X-ray and neutron S(q), T(r)/G(r) and the relaxed-versus-annealed comparison,
  each with its `--analyse` command line. Uses the production analyser directly
  and needs no MLIP.

### Fixed

- **Pure pnictogens and chalcogens got the wrong target CN.** The
  `low_coordinated_element` class had no coordination rule, so As and Sb fell
  through to the metal rule (CN 8, tolerance 2) and P, S, Se, Te and C got no
  target. They now follow 8 − N: 3 for P, As and Sb, 2 for S, Se and Te, and
  3 for C (the sp2 network its packing factor assumes).

- The sdist ships `examples/reference_a_*.yaml`; Tutorial 8 and the `--reference`
  examples of the documentation read them.

## v1.0.0rc5 (2026-10-14)

### Added

- **Buckingham+Coulomb on the torch-sim engine** (#76). `--engine torchsim` now
  accepts the classical potential: the pair tables and an Ewald sum (or the
  damped-shifted-force kernel for `coulomb_method: wolf`) are assembled into
  torch-sim's batched model, with stress, so a whole BKS silica ensemble relaxes
  and anneals in one GPU batch. Agrees with the NumPy calculator to ~2e-4
  eV/atom with Ewald and 0.1 % in the forces.
- `examples/softwarex_*.slurm` and `examples/softwarex_bks_sio2.yaml`: the
  generation, anneal and analysis jobs behind the illustrative examples of the
  software paper (a-Ga2O3, a-TiO2, a-InGaZnO4 and a-SiO2 with a foundation MLIP;
  a-SiO2 with the BKS potential on the ASE and torch-sim engines, its cubic-cell
  relaxation and a 10 K/ps slow quench), in the shared Slurm conventions of the
  other examples. Documented in the HPC guide.
- Declared per-descriptor precision tolerances and ensemble convergence
  reports via `--convergence`, repeatable `--tolerance NAME=VALUE`, YAML and
  Python. Order-independent Student-t half-width planning curves, per-descriptor
  and overall additional-structure estimates, and text/JSON/CSV/PNG/PDF exports
  retain missing-data counts and forecast assumptions. Seeded void sampling
  now assigns draws in a canonical geometry order so shuffled input structures
  also preserve its convergence observations. Automatic neighbour cutoffs
  likewise use a canonical order while per-structure output retains input order.
- `--mq-ensemble` now defaults to adaptive burn-in and snapshot spacing based
  on energy/volume autocorrelation and the slowest species' diffusion.
  `snapshot_sampling.{json,txt}` reports the selected frames and estimated
  effective independent count; short holds can produce fewer snapshots than
  requested. Resume checks preserve the snapshot-to-quench mapping. Explicit
  `--select uniform` / `last` retain legacy selection; standalone extraction
  and batch trajectories can opt in with `--select decorrelated`.
- Opt-in void distributions, bridging/non-bridging oxygen speciation,
  stress-derived elastic tensors and Voigt/Reuss/Hill moduli, and harmonic
  vibrational DOS through Python, CLI and YAML. Each supports per-structure
  JSON, CSV and figure exports. Elasticity and VDOS use the selected live
  ASE/MLIP calculator; geometric descriptors remain calculator-free.
- ACE and LAMMPS backends for every calculator mode (#66). `--model-path` with
  a pacemaker `.yaml` / `.yace` / `.ace` file evaluates an ACE potential with
  pyace (`pip install "amorphgen[ace]"`), and `--pair-style` / `--pair-coeff`
  (or a `lammps_params` YAML block) run any LAMMPS pair style through ASE's
  LAMMPSlib (`pip install "amorphgen[lammps]"`). Elements always map to the
  LAMMPS types named by the `pair_coeff` lines, whatever the atom order;
  potential paths are resolved where `amorphgen` runs; run manifests hash the
  potential files. Both run on the CPU in float64 and supply stress; neither
  runs on the torch-sim engine. `--model` and `--model-path` can now be given
  together.

### Fixed

- **torch-sim MD ran with a Langevin friction about 100x too strong** (#74,
  #75). torch-sim converts the unit-carrying `gamma` keyword only when the
  integrator is passed as its enum; the batched NVT stages passed a wrapped
  integrator, so the friction arrived unconverted. The thermostat reported the
  right temperature but the atoms barely moved (a-As, 72 ps at 1500 K: 1.4 A
  mean displacement instead of 10 A; anneal energy gain +35 instead of
  +7 meV/atom). The factor is now read from torch-sim's own unit table, with a
  regression test against the enum integrator. **Hybrid-ensemble and batch
  quench results produced with `--engine torchsim` between rc4 and this
  release should be re-run.** Runs on the ASE engine were never affected.
- **Ring statistics traced one cation only in multi-cation compounds.** The
  auto-detected ring network took the least electronegative element as its
  only node, so a-InGaZnO₄ was analysed as a Zn–O–Zn sub-network (one third of
  the cations; Ga and In absent from the graph) and reported that network's
  triangles as the oxide's ring statistics, under a header that did not say so.
  With three or more elements every non-anion element is now a node and the
  anion(s) the bridge, by the same charge-balance rule the coordination and
  connectivity reports use for a bond (`anion_elements`), each node–bridge pair
  with its own auto cutoff, and a ring size counts nodes of any species. The
  report names the nodes. `bond_pair` and `--rings` accept a `/`-joined node
  group (`Si/Al-O`); one- and two-element systems are unchanged. The report
  also notes when nearly every edge closes a 3-ring, which is what a close-packed
  oxide gives and what the shortest-ring statistic cannot separate. **Re-run
  ring statistics of compounds with more than one cation.**

- Stage 3 preserves the input cell and bond lengths before heating. Cubic
  reshaping now requires an explicit `melt: make_cubic: true` setting.
- Ensemble collection handles flat single-input batch outputs, including the
  default `--mq-ensemble -n 1` and one-input array jobs. Missing expected finals
  raise an error. The quench-array example uses a separate directory per task.
- Stage 7 inherits all `opt:` settings and applies partial `final_opt:` or CLI
  overrides without dropping unrelated YAML optimisation settings.
- The pipeline and standalone stage/batch entry points forward `--dtype` /
  `default_dtype` to their calculators instead of using the backend's default
  precision.
- Conversion refuses destinations that would overwrite an input, including
  symlink and hardlink aliases, before writing any converted files.
- Torch-sim rejects an invalid explicit `--model-path` instead of falling back
  to a foundation model.
- Pipeline and random generation resume refuse changed settings before
  modifying saved outputs, including seeds, density/placement parameters,
  stage protocols, and model identities. Pipeline resume also checks input
  contents, stage completion records and readable checkpoints. Old outputs
  without complete settings provenance require a fresh directory. Exclusive
  `.amorphgen.lock` files prevent concurrent writers and release ownership
  automatically on exit or process termination.
- `--stages 1` and `--stages 7` resolve a relative `--model-path` against the
  directory `amorphgen` runs in, not the work directory.
- Stage functions called without a calculator pass `classical_params` (and the
  new `lammps_params` / `ace_params`) to the calculator they build.

### Removed

- The historical experiment scripts and configurations that drove earlier
  development studies (IrO2, the class benchmark, torch-sim benchmarks, PCM
  chalcogenides, the SiO2 anneal tests, their YAML configurations and the
  GeTe/HfO2/IrO2 reference files) are no longer shipped in `examples/`; the
  directory keeps the configuration templates, the Ga2O3/GeO2/SiO2 reference
  files, the validation data, the generic Slurm examples and the software-paper
  scripts. The removed files remain in the repository history.


## v1.0.0rc4 (2026-09-24)

### Added

- **Random-gen placement 4–10x faster.** Profiling a 600-atom SiO2 placement showed 96 %
  of the 39 s in the min-CN repair pass, a Python loop making 1.4 million small NumPy
  calls. Its candidate search is now batched (128 trial positions per distance
  evaluation) and an atom whose environment yields no candidate for 10 consecutive
  batches is treated as saturated for that pass instead of exhausting the 2500-draw
  budget. 600-atom SiO2: 33 s -> 9 s; 350-atom IGZO: unchanged 3.3 s; repair outcome
  within the seed-to-seed scatter of the old pass. **Behaviour change:** the random
  draws of the repair pass differ, so a given `seed` gives different (still
  reproducible) structures than rc3-era builds for compositions that need repair.

- **Batched MD through torch-sim** (`--hybrid-ensemble --engine torchsim`): stages 4–7 run
  for all structures at once (NVT-Langevin with per-step temperature schedules for the
  quench, then batched relaxation). Same per-run files and `final/` collection as the ASE
  path; NVT only; seeded. `amorphgen/utils/torchsim_md.py`, `batch_quench.run_torchsim`.
  Resume is run-level and frame-level: a chunk killed inside an MD stage continues
  from the last frame common to all its runs (momenta included), so a walltime kill
  costs at most 100 steps.

- **`--batch-size auto`** (the new default for the torch-sim engine): the chunk size is
  taken from a GPU memory probe of the first structure (a short relaxation or MD
  block), using about 40% (relaxation) or 50% (MD) of the card. An integer still fixes
  it; on CPU `auto` is 16. `torchsim_engine.estimate_batch_size()`.

- **`--indices SPEC`** (`80-90`, `0,5,7-9`) for `--random-gen` and `--batch-opt`, and
  `--pattern GLOB` for `--batch-opt`: generate or relax only selected structure
  indices. Seeds are index-derived, so a split ensemble is identical to a full run.

- **Optional torch-sim engine** (`pip install "amorphgen[torchsim]"`, `--engine torchsim`
  or `engine: torchsim`): `--batch-opt` and `--random-gen --relax` relax all structures in
  one batched torch-sim FIRE call (MACE, SevenNet, LJ; CUDA or CPU) instead of one after
  another through ASE; outputs are identical in name and format. CHGNet/Buckingham stay on
  the ASE engine. Python 3.12+ only; no Apple MPS. The optimiser (`-O`) carries over
  (LBFGS default) and, with a cell filter, convergence requires |P| < `pressure_tol_gpa`
  (default 0.02 GPa) as well as the force tolerance. Relaxation runs in chunks
  (`--batch-size`, default `auto`, see below) with outputs written per chunk, and `--resume` skips
  already-relaxed structures. The GPU cache is cleared between chunks and a CUDA
  out-of-memory error splits the chunk in half and retries instead of aborting the job.
- **`--analyse` counts each structure once** when a directory holds the same stem in
  several formats (the optimiser writes `.xyz` and `.cif`); priority xyz > extxyz > vasp > cif.

- **Global `seed` / `--seed`** for end-to-end reproducibility. Previously only the
  random placement was seeded; the velocity initialisation and the Langevin thermostat
  of stages 2–6 used ASE's unseeded generator, so two runs from the same seed gave
  different trajectories. A top-level `seed:` now derives a separate NumPy stream per
  stage and per run directory (SeedSequence) for both. Limits (GPU MLIP forces,
  frame-level resume) are documented in the YAML guide.

- **Polyhedral connectivity analysis** (`--connectivity`, `StructureAnalyser.polyhedral_connectivity()`,
  YAML `connectivity: true`): corner/edge/face sharing between cation-centred polyhedra
  and the fraction of cations in edge- or face-sharing pairs, the descriptor that
  separates a corner-sharing network glass from a random packing with the same
  short-range order. Validated on cristobalite (100 % corner) and rutile (2 edge + 8
  corner links per Ti).

- **`--rings [PAIR]` and `--voronoi [ELEMENT]`** for `--analyse` (YAML: `rings:`, `voronoi:`
  in the `analysis` block). Ring statistics and Voronoi indices were previously
  reachable only from YAML and only printed; they are now printed, appended to
  `--save-report`, and written as `analysis_rings.{csv,png}` / `analysis_voronoi.csv`.

- **`--version`** prints the installed AmorphGen version.

### Fixed

- **Review round 2 (~40 findings), the ones that changed results silently:**
  temperature ramps ran one extra segment at `T_start`, so the realised rate was
  n/(n+1) of the configured one (0.68× for T_step 1000); a negative `rate` collapsed a
  quench to one step per segment; the block-average equilibration test compared block
  means with the whole-run SEM (√n_blocks too strict); Gaussian-smoothed g(r) fell to
  ~0.5 at rmax because `np.convolve(mode='same')` zero-pads; bond angles in mixed-cation
  oxides included cation–cation contacts (Mg–Zn–O); bond counts were doubled; the
  direct S(q) could miss q-vectors in skewed cells; the Voronoi/temperature running
  window ignored the frame stride. All fixed.
- **Crashes / lost output:** the optimiser `.traj` was never written (manual `step()`
  loop bypassed ASE's observers); `traj_format: xyz` broke `--resume` and `lammps-dump`
  could not be written (formats are now `extxyz` and `traj`, `xyz` an alias); a torn
  last trajectory frame discarded the whole checkpoint (now truncated to the complete
  frames); `convert` overwrote `s.xyz`/`s.cif` → `s.vasp`; mixed-case model names
  (`MACE-MPA-0`) failed; Ewald raised an unhelpful error without a cell and had no
  neutralising background for non-neutral cells; LJ dropped self-image pairs beyond L/2;
  resumed MD logs restarted Step/Time at 0; a pair missing from a user cutoff dict fell
  back to the largest cutoff instead of "not bonded".
- **Config / CLI:** values typed with their default value were ignored in several modes
  (`-C FrechetCellFilter`, `-n 1` in `--extract-snapshots`, `-f 0.01` with `--relax`,
  `--format`, `--cutoff`, `--sq-weighting`); YAML `opt:` was dropped by
  `--hybrid-ensemble`/`--batch-opt` and `--random-gen --relax`; `1e-3` in YAML was read
  as a string; `--mq-ensemble`, `--hybrid-ensemble`, `--batch-quench` and
  `--extract-snapshots` all defaulted to `melt_quench_run/`; `_load_classical` mutated
  the caller's config.
- **Random-gen retry ladder:** the cell-expansion rungs are skipped (with a log line)
  when the density or cell length is fixed by the user, instead of silently doing
  nothing; a density cut by expansion is now logged as a WARNING with the percentage; a
  reduced minsep no longer carries over after a skipped structure; covalent
  nonmetal–nonmetal bonds (P–O, S–O, C–N) are no longer softened by `reduce-minsep`;
  atoms stay inside the box with `pbc=False`.

- **Ring statistics used the wrong nodes.** Auto-detection of the ring network
  sorted element symbols, so for SiO₂ it took O as the ring node and reported
  3-rings for cristobalite; single-element networks (a-Si) were routed through a
  bridging atom of the same species and also gave 3-rings. Nodes are now the
  least electronegative element (cation / network former) with the most
  electronegative as bridge, and single-element networks use the direct bonds:
  cristobalite and diamond both report 6-rings. **Re-run any ring statistics
  produced without an explicit `bond_pair`.**
- **Heating/cooling ramps crashed with `npt_method: mtk`** (`IsotropicMTKNPT`
  has no `set_temperature`) and with `parrinello-rahman` (the trajectory hook
  wrapped the live atoms between segments, which ASE's NPT integrator rejects).
  A `set_md_temperature` helper updates every integrator's target temperature,
  and the hook now writes a wrapped copy (with energy/forces) instead.
- **`--random-gen` dropped the automatic CN tolerance** (`target_cn, _ = ...`),
  so CLI and batch runs placed with tolerance 0 while the Python API used the
  class default (e.g. 2 for alloys) and failed placement more often.
- **Batch "reduce M-M minsep" rung used a CN-unaware table**, replacing the
  CN-aware minseps generate_random builds (Si–O 1.33 → 1.44 Å for SiO₂), so the
  step meant to ease placement made it harder. The batch path now builds the
  same CN-aware table.
- **Pipeline defaults differed with and without `--config`.** CLI parser
  defaults (eq_high NVT 10 000 steps, eq_premelt 50 000, eq_low 10 000)
  disagreed with `DEFAULT_CONFIG` (NPT/MTK 20 000, 100 000, 20 000), so a YAML
  containing only `model:` silently changed the protocol. Parser defaults now
  come from `DEFAULT_CONFIG` and only typed flags are passed as overrides in
  both modes. **Behaviour change:** bare-CLI runs now use the documented
  `DEFAULT_CONFIG` protocol (stage 4 NPT/MTK, longer equilibrations); pass the
  flags explicitly to keep the previous values.

- **`--random-gen` resume is now seed-stable.** Per-structure seeds are derived from the structure *index* (via `SeedSequence`) rather than a running counter that advanced on every attempt and was not advanced for skipped indices, so a `--resume` run now reproduces exactly the structures a fresh run would generate, while retries of a failed placement still draw fresh randomness. **Behaviour change:** the seed→structure mapping changed, so a given `seed` (YAML `random_gen: seed:` / API `seed=`) now produces *different* (but reproducible and resume-stable) structures than it did before this release. Regenerate rather than expecting old seeds to reproduce old structures.

### Added after the rc4 upload (on GitHub main, 2026-09-24; not in the rc4 wheel on PyPI)

- **`--sq-partials`** (YAML `sq_partials: true`) for `--analyse --sq`: the Faber-Ziman
  partial structure factors S_ab(q) of every element pair, previously reachable only
  through `structure_factor_direct(partials=True)`. First-peak positions are printed,
  `s_<A-B>` columns are appended to `analysis_sq.csv` and `analysis_sq_partials.png`
  is written. Direct method only.
- **`--pair-panels`** (YAML `pair_panels: true`): one small panel per element pair for the
  partial g(r) (`analysis_rdf_panels.png`) and, with `--sq-partials`, for the S_ab(q)
  (`analysis_sq_partials_panels.png`). `plotting.plot_pair_panels()` is the helper.
- **Per-pair cutoff overrides on the CLI**: `--cutoff "In-O=2.6,Zn-O=2.3"` fixes the
  named pairs and keeps `auto-rdf` for the rest; `"auto,In-O=2.6"` or `"2.4,In-O=2.6"`
  change the base rule. A YAML/API cutoff dict that lists only some pairs is now
  completed from `auto-rdf` (previously the unlisted pairs were silently "not bonded");
  an optional `default` entry sets the base. The report header names the overrides.
  `cutoff.parse_cutoff_spec()` / `resolve_cutoffs()`.
- **Total coordination** in the report for elements bonded to several partner types
  (O in IGZO: one line for O surrounded by Ga + In + Zn, next to the per-pair O-Ga,
  O-In, O-Zn entries). `StructureAnalyser.total_coordination(centre, partners)`;
  `--total-cn O` / `--total-cn "O:In+Ga"` (repeatable; YAML `total_cn:`) request a
  chosen centre and partner set.
  Requested totals are also plotted (`analysis_cn_total.png` + CSV).
- **Total g(r) always in `analysis_rdf.csv`** (`g(r)_Total` column) for every system;
  the plot still draws it only with `--total-rdf`.
- **Conda environment files** in `build_tools/`: `environment.yml` (env `amorphgen`)
  installs the checkout in editable mode with MACE + CHGNet, and `environment_dev.yml`
  (env `amorphgen-dev`) adds the torch-sim engine, pytest and the Sphinx toolchain.
  Both install through the `pyproject.toml` extras, so the dependencies are declared in
  one place. `conda env create -f build_tools/environment.yml`.
- **Wider CI.** Every push and pull request to `main` and `dev` now also runs the
  torch-free suite on macOS; the torch-sim engine, CHGNet and pymatgen tests
  on CPU-only PyTorch (previously skipped in CI), with a coverage report; the suite with
  every dependency at the lowest version `pyproject.toml` allows; the suite against the
  built wheel; and a ruff check for syntax errors and undefined names. The docs build
  treats Sphinx warnings as errors and runs for `dev` too, the `build_tools/` conda
  environments are built and tested when they or the extras change, and the weekly
  canary covers SevenNet (`7net-0`) as well as CHGNet. See `CONTRIBUTING.md`.
- **Python 3.13 and 3.14.** The torch-free suite now runs on Python 3.10 to 3.14 on
  Linux, and on 3.14 (was 3.12) on macOS, and the classifiers list 3.13 and
  3.14. The `backends` job and the `build_tools/` conda environments stay on 3.12:
  CHGNet 0.4.2 publishes wheels up to 3.12 only, so on 3.13 and 3.14 pip compiles it,
  which needs a C compiler.
- **Supported platforms stated.** AmorphGen supports Linux and macOS, the platforms CI
  tests; native Windows is not supported (use WSL). The installation docs and the
  classifiers now say so.
- **`CITATION.cff` and `CODE_OF_CONDUCT.md`.** GitHub's "Cite this repository" button
  now gives the reference the README asks for, in APA and BibTeX. The code of conduct
  adopts the Contributor Covenant 3.0 and says where to report a problem. A test checks
  that `CITATION.cff` names the current release, so a version bump has to update it.

### Fixed after the rc4 upload (on GitHub main; not in the rc4 wheel on PyPI)

- **Which contacts count as first-shell bonds, and which run gets which MD seed
  (2026-09-29).** Two rules that several parts of the package share were rebuilt after a
  sequence of code reviews.

  *Bonding pairs.* The coordination report, the total coordination, the bond angles and
  the CN plot all ask one question: is an A-B contact a bond? The answer used to come
  from a fixed anion list, which failed whenever an element on it was acting as the
  cation. TeO2 and SO3 had no bonds at all (every pair was anion-anion, so the
  coordination table fell back to Te-Te and the angles came out empty, visible as a blank
  CN column for TeO2 in the class benchmark); sulfates, nitrates and hydroxides lost their
  S-O, N-O and O-H bonds the same way. Which elements are anions is now derived from the
  composition by charge balance: every element of the anion table starts as a candidate,
  and one is promoted to cation only when that brings the compound closer to neutrality.
  The most electronegative element is never promoted, so an off-stoichiometry or
  defective cell always keeps an anion. That single criterion reproduces the chemistry
  without a table of exceptions: tellurium is the anion in CdTe and the cation in TeO2 and
  in a tellurite, sulfur the anion in ZnS and in La2O2S but the cation in a sulfate,
  hydrogen the anion in LiH and the cation in a hydroxide. It also leaves real cells
  intact, because promoting their major anion would overshoot far past neutrality: the
  mixed-chalcogen glasses (Ge-S-Se, Ge-Se-Te) keep Ge-Se and Ge-Te, F-doped silica keeps
  Si-O, an oxygen impurity in NaCl keeps Na-Cl and LiPON keeps P-N. Verified on about 40
  compositions.

  Two further corrections to the same rule. Cation-cation contacts are no longer bonds
  even when the radii table calls them covalent, which used to inflate the total
  coordination in aluminosilicate and soda-lime glasses (Si-(Al+O) = 5) and add spurious
  angles. And a same-element pair is a bond only in a single-element system or a
  composition that is at least 70 % metal atoms, which keeps Ni-Ni in Ni80P20, Fe-Fe in
  Fe80B20 and Cu-Cu in CuZr while dropping Ga-Ga in GaAs, Ti-Ti in TiC and Be-Be in Be2C.
  The analysis call sites pass element counts rather than a bare set so that fraction can
  be computed.

  *MD seed streams.* Runs that shared a `--seed` could share their velocities and
  thermostat noise: the run index came from the `run_NNNN/` directory name alone, and a
  single-snapshot run writes straight into the work directory, so every SLURM array task
  drew the same numbers. A run's index is now its `snapshot_NNNN` number when the
  filename has one and its position in the loop otherwise, which keeps a run's seed
  stable when the input set changes or a resume selects differently. That local index is
  then banded by where the run's scope came from. Each source has its own range: an
  explicit `--run-index` on an ensemble, a `SLURM_ARRAY_TASK_ID` on an ensemble, the same
  two on the single-structure pipeline, and no scope at all. Two runs therefore share a
  seed stream only when they come from the same source with the same scope and the same
  local identity. That includes a pipeline run started inside a `run_NNNN/` directory,
  the usual SLURM pattern `cd run_$SLURM_ARRAY_TASK_ID && amorphgen ...`, and the
  directory name now has to match exactly, so a folder called `myrun_2` is not mistaken
  for one. The banded value travels under its own config key, which a config file may not
  set, so a stage cannot mistake a local index for an explicit one and band it twice.
  Out-of-range values are refused rather than wrapped, since folding `snapshot_100003`
  onto `snapshot_0003` would silently merge two streams, and every snapshot filename is
  checked before the first run starts rather than when its turn comes. A pipeline run
  started in `run_0003/` and one given `--run-index 3` get the same index on purpose:
  both say "this is run 3" of the same workflow. **Behaviour change:** these indices are
  seed labels and they have moved, so a run resumed across this change draws different
  velocities and thermostat noise from that point on. Finish a running ensemble before
  updating, or regenerate it.

  *Classification.* The metal-rich metalloid-glass rule no longer reaches the s-block:
  Li3P, Na3Sb and Cs3Sb are Zintl phases and keep their pnictide treatment, while
  Ni80P20, Fe80B20 and Pd80Si20 remain alloys.

- **`--tr`: the total correlation function T(r) = 4 pi r rho g(r)**, the curve a
  diffraction paper plots beside S(q) (`StructureAnalyser.total_correlation()`,
  `rdf.compute_total_correlation()`). It follows the experiment's own route: the
  weighted S(q), then the Fourier transform over the measured q range, then the
  4 pi r rho factor, with `--tr-qrange` and `--tr-window` exposing the two choices
  that decide whether two curves can be compared at all. The reduced PDF G(r) comes
  with it, and `rdf.coordination_from_Tr()` integrates a peak of r*T(r) for the
  coordination number a diffraction paper would quote. This is NOT the unweighted
  `--total-rdf` curve: for a multi-element system the scattering weights matter, and
  in IGZO the indium correlations dominate the X-ray weighted one.
- **`--tr-scan`**: sweeps the T(r) transform choices, qmax and the window, and reports how
  far the first peak and its integrated count move (`rdf.scan_Tr_qmax()`,
  `rdf.format_Tr_scan()`). Those two are properties of the measurement, not of the model,
  so a comparison should carry that spread rather than imply a precision the transform
  does not have. On a-IGZO the first peak sits at 2.07-2.12 A across qmax 12-25 with a
  Lorch window and 2.07-2.15 A without one, where the ripple narrows the integration
  window and the count drifts from 2.8 down to 1.7.
- **The T(r) first-peak finder no longer locks onto the truncation ripple.** A peak now
  has to stand out, with a prominence of at least a fifth of the largest in the curve,
  sit above 1 A, and have `g(r)` above 0.5. Height alone could not do it: `T(r)` grows as
  `4 pi rho r`, so a fraction of the maximum is a threshold on r rather than on the
  structure, and the ripple that precedes the first shell cleared it. Over 96 transforms
  of eight amorphous systems at six values of qmax the old rule missed the first shell by
  more than 0.35 A in 25 cases, every one of them without a Lorch window; the new rule
  misses 2, both at qmax 12 and for different reasons: one skips a weak first shell in
  favour of the taller second, the other is residual ripple. The integration window is
  also clamped at 1 A, so a Lorch-broadened first shell with no clear minimum before it
  no longer prints a lower bound down at 0.6 A. The unwindowed transform of a-Al2O3
  reported a first peak at
  1.3 to 1.5 A with a coordination number of 0.01, against a real Al-O shell at 1.82 with
  3.7. The bar for `g(r)` is deliberately well below 1, because with one heavy scatterer
  the real first shell can sit under the average: the Cu-O shell of Cu2O has a weighted
  `g` of 0.81. Every `none` row of `--tr-scan` and every `--tr-window none` summary was
  affected, and the scan's advice line blamed the q range instead.
- **Behaviour change, hybrid-ensemble seeds.** `_run_seed_index` promised that a run's
  MD seed survives a change to the input set, but it read the index only from a
  `snapshot_NNNN` name, so the `random_NNNN` files a hybrid ensemble is fed fell back to
  the loop position. It now reads `snapshot_`, `random_`, `struct_` and `hybrid_` names.
  A hybrid ensemble resumed across this change gets different seeds for its remaining
  runs than for those already finished; start such a set again if that matters.
- **The T(r) summary now reaches the saved report.** `--save-report` writes the file
  before the S(q) and T(r) blocks run, so the peak line and the `--tr-scan` table were
  printed but never saved. Both are appended to the file now, as the ring statistics are.
- **A relaxation no longer reports a false placement stall.** The density line added
  with the warning above was printed after `--relax` had moved the cell, so it compared
  the relaxed density with the placement target and claimed "placement stalled and the
  cell was expanded" on any relaxation that shifted the density by more than 2 %, which
  is most of them. The placement is now measured before the relaxation and reported as
  `placed at ...`; the relaxed value keeps its own `Final density` line.
- **The seed reached the ASE engine only.** `--hybrid-ensemble --engine torchsim` seeded
  its batched MD from the stage, chunk and resume offset alone, so two SLURM array tasks
  running the same inputs with one `--seed` drew identical momenta and thermostat noise:
  the problem the run-index work had just fixed for the ASE path. The job's run index is
  now part of the torch-sim seed as well.
- **SO3 and SeO2 densities were half their true value.** The rule that gives a non-metal
  acting as an oxide cation its positive Shannon radius only fires when the table lists
  one, and sulfur and selenium had only their anionic state, so both fell back to an
  anion radius four times too large (SO3 1.10 against 1.92 g/cm3, SeO2 1.66 against
  3.95). Their positive states are now in the table, and a non-metal that is promoted to
  cation but has no positive state falls back to its covalent radius. The rule is gated
  on the element actually being a cation in that compound, which charge balance decides,
  so the chlorine of an oxychloride, the nitrogen of an oxynitride and the hydrogen of a
  hydroxide keep their ionic radii: giving them covalent ones halved the cell and doubled
  the density (BiOCl 1.50 of its crystal value instead of 0.75, Si2N2O 1.98 instead of
  0.78). `anion_elements()` moved to `utils.radii`, where the radius selector can reach
  it, and is re-exported from `analysis.structure`.
- **Placement no longer changes the density silently.** The auto-expand and
  auto-retry:minsep messages were `logger.info`, and the package configures no logging
  handler, so a 20-40 % density loss was invisible on the CLI. They are now warnings
  (visible with no logging setup), and `batch_random` prints and logs every structure's
  achieved density, with an explicit `WARNING: density X, -44% from the requested Y`
  line whenever it misses the request by more than 2 %. Soft-packed structures are
  marked `[soft-packed at the requested cell]`.
- **Soft-pack instead of cell expansion when placement jams.** Random sequential
  addition stalls near a 0.38 hard-sphere fraction, which the estimated density of
  dense oxides (MgO, BeO), alloys, borides and large-cation nitrides reaches, and the
  old response expanded the cell 5 % per retry, silently losing 20-30 % of the density
  (benchmark: MgO placed at 1.99 instead of 2.67 g/cm3, CuZr 5.13 instead of 5.94, ZrN
  5.38 instead of 6.22). The first response is now a soft pack at the same cell:
  placement with floors x0.72, then iterative overlap removal (`_push_apart`) until
  every pair reaches 0.985 of its floor, which succeeds up to a hard-sphere fraction
  of about 0.6. All five jamming benchmark classes now keep their estimated density;
  `info["soft_pack"]` marks the structures. Expansion remains the fallback.
- **Density rules caught by the 100-system class benchmark (2026-09-28).** Ni80P20,
  Fe80B20 and other metal-rich metalloid glasses were classed as pnictides / borides
  (Ni4P estimated at 0.48 of the glass density; now alloy, 0.90). P2O5 fell through to
  the default class and phosphorus took its P3- anion radius (0.36 of the glass
  density; now covalent_oxide with P5+, 0.85). Be2+ had no Shannon radius, so Be3N2
  was routed to the large-cation nitride class (0.47 of crystal; now
  small_cation_nitride, 0.77). Sulfide and selenide network glasses (GeS2, GeSe2, As2S3,
  As2Se3) were 17-48 % too dense under the II-VI chalcogenide factor; a new
  `chalcogenide_glass` class (packing 0.23, Ge/Si/As/Sb/B/P cations, S/Se anions) puts
  them within 13 %. Tellurides, III-V pnictides, MB2 / MB6 borides and BeO are
  unchanged. Side effect: BeF2 now uses the Be2+ radius and estimates 1.13 of the glass
  density (was 0.97 through an accidental covalent fallback).
- **`--seed` did nothing on the torch-sim engine.** torch-sim draws initial momenta and
  Langevin noise from its state generator, which started from torch-sim's own fixed
  default seed, so every batch and every resume got identical velocities and noise
  whatever seed was set, and ensemble members were not independent. The state
  generator is now seeded from (seed, stage, chunk, resume offset); with no seed each
  batch gets fresh entropy. Test: seeds 1 and 2 now give different trajectories.
- **SevenNet could not be built on the torch-sim engine**: its wrapper is float32-only
  and multi-fidelity checkpoints need a modal; both are now set as on the ASE path.
- **`--hybrid-ensemble --engine torchsim` failed with default settings** (stage 4 defaults
  to NPT, which torch-sim does not run): unset MD stages now switch to NVT with a note;
  an explicit NPT is refused before anything starts.
- **Resume could turn a `traj_format: traj` trajectory into extxyz.** The torn-frame
  repair rewrote the file in the format guessed from the `*_traj.xyz` name; it now keeps
  the file's real format (binary trajectory or extxyz), so the resumed stage can append.
- **CN plot of multi-cation compounds showed a cation-cation pair.** For IGZO the
  mirrored-bars layout picked Ga-In / In-Ga (second-shell contacts) because the
  reciprocal-pair search ran over every pair. The plot now uses bonded pairs only:
  binary oxides keep the mirrored layout, multi-cation compounds get one panel per
  cation-centred pair (Ga-O, In-O, Zn-O) plus the anion total (O-(Ga+In+Zn)), which
  also goes into `analysis_cn.csv`.
- **Lower bounds that could not work.** `ase>=3.22` and `matplotlib>=3.5` allowed
  versions that break: `import amorphgen` needs `ase.filters` (ASE 3.23), the `mtk`
  barostat (the stage-4 default) needs `IsotropicMTKNPT` (ASE 3.25), and before 3.6.1
  matplotlib's `violinplot` (the density panel of `--analyse --save-plot`) raises
  `IndexError` with numpy >= 1.24. The bounds are now `ase>=3.25` and
  `matplotlib>=3.6.1`, and the new `min-deps` CI job tests them.
- **`--random-gen` failed on Windows.** `random_gen.log` was written in the locale
  encoding, and cp1252 cannot encode the `→`, `ρ` and `Δχ` of the auto-derive line, so
  `batch_random` raised `UnicodeEncodeError` before placing a structure. The log is now
  written, and read back by `rank_from_log`, as UTF-8.
- **Tutorial 1 stopped with a `NameError`** in its summary table: `cn_all_unrelaxed` was
  no longer defined. The cell now computes the unrelaxed In-O coordination itself.
- **ASE cross-references in the docs** pointed at the retired wiki.fysik.dtu.dk
  inventory; they now resolve against docs.ase-lib.org.
- **License metadata in the PEP 639 form.** `license = "MIT"` (an SPDX expression) and
  `license-files = ["LICENSE"]` replace the `{text = "MIT"}` table and the `License ::`
  classifier, which setuptools deprecated and stops accepting on 2027-02-18. Building
  from source now needs setuptools >= 77 (pip's isolated builds fetch it), and the
  distributions carry `Metadata-Version: 2.4`, so uploading them needs twine >= 6.1.
- **No deprecated ASE MD calls.** Initial momenta come from `thermalize_momenta`, the
  ASE 3.29 name for `MaxwellBoltzmannDistribution` (the old name is used on ASE
  3.25-3.28), and the NVT Langevin thermostat runs with `fixcm=False`, since ASE 3.28
  deprecates `fixcm=True` for not sampling NVT exactly. **Behaviour change:** NVT stages
  no longer pin the centre of mass. It diffuses (about 0.5 Å in 10 ps for 108 Cu atoms
  at 300 K), a rigid translation that leaves the structure, temperature and energy
  unchanged, but seeded NVT trajectories differ from earlier versions (they stay
  reproducible). ASE's suggested `FixCom` constraint is not used: it would stay on the
  atoms, and `IsotropicMTKNPT` rejects constrained atoms. The equilibration MSD
  (`compute_msd`) is now measured relative to the centre of mass, so a drift of the
  whole system, from this or from the net momentum that the `mtk` and
  `parrinello-rahman` integrators conserve, no longer reads as diffusion.
- **`cell_filter: cubic` without ASE's deprecated `ExpCellFilter`.** The isotropic cell
  relaxation, the default of `--random-gen --relax`, `--batch-opt` and
  `--hybrid-ensemble`, now runs through `FrechetCellFilter` with hydrostatic strain,
  which gives the same forces as `ExpCellFilter` for this deformation. It uses
  `exp_cell_factor=1`, `ExpCellFilter`'s scale for the cell forces, so the convergence
  test still requires |P| V < fmax; `FrechetCellFilter`'s default divides the cell
  forces by the number of atoms, which would let a relaxation stop at about 0.1 GPa at
  fmax = 0.01 eV/Å. In a check on a strained 108-atom Cu cell, every ASE optimiser took
  the same number of steps with either filter. An explicit `-C ExpCellFilter` still
  selects ASE's deprecated filter.
- **Bond-angle plots left out angles above 178°.** The histogram bins of `--analyse
  --save-plot` and of the ensemble comparison plots ended at 178°, so linear triplets
  (every Si-O-Si of ideal β-cristobalite, the trans O-M-O of an ideal octahedron) were
  not counted, and a triplet type with only such angles became an invisible NaN curve.
  The bins now end at 180°, which adds a 179° row to the comparison plots' `angles.csv`.
- **File handles closed.** The torch-sim batch quench wrote `batch_size.json`, and on
  resume rewrote the stage logs, through file objects it never closed, leaving the
  flush to the garbage collector.
- **A quiet test suite.** `pytest test/` reported about 9,900 warnings, nearly all NumPy
  2.5's deprecation of setting `ndarray.shape`, which ASE 3.29 triggers inside
  `Atoms.copy`, the MD integrators and the `.traj` reader. That warning and the
  TorchScript and `weights_only` notices of loading a MACE model are now filtered in
  `pyproject.toml`, and the tests that raised warnings of their own (unclosed files,
  Berendsen MD started from rest, expected warnings not asserted, a class-scoped fixture
  written as a method, which pytest 10 rejects) are fixed.
- **Next steps after `--random-gen` found no structures.** `--random-gen` writes to
  `<work-dir>/random_initial/` (and `random_opt/` with `--relax`), but the README, the
  `--examples` text and several guides passed `<work-dir>` itself to `--batch-opt` or
  `--hybrid-ensemble` (and `<work-dir>/random_0000.xyz` to the pipeline), and
  `--batch-opt` then exited 0 having done nothing. The examples now name the
  subdirectory, `--batch-opt` exits 1 when it has nothing to optimise, and
  `--batch-opt`, `--hybrid-ensemble` and `--batch-quench` given a random-gen work dir
  name the subdirectory that holds its structures.
- **CHGNet with `default_dtype: float64` failed only after hours of MD.** The CHGNet
  configs in the MQ-ensemble and YAML guides set float64, which CHGNet does not support,
  and under `--mq-ensemble` the error came in phase 3, after stages 1-4, because the
  melt-quench stages build their calculator without `default_dtype`. The configs now
  leave it at `auto`, and the CLI refuses the combination before any work starts.
  **Behaviour change:** the 7-stage pipeline, which ran such a config at float32
  without saying so, now refuses it too.
- **Flags and example files the docs referred to but that do not exist.** The sweep
  example used a `--quench-rate` flag (now `--quench-steps-per-T`), and the validation
  page, the MQ-ensemble guide and a docstring named `examples/hybrid_stages_4567_cuda.yaml`,
  `examples/mq_stages_1234_cuda.yaml`, `mq_stages_567.yaml`, `examples/hpc/` with its
  SLURM scripts, and `examples/test_structure_factor.py`, none of which were ever
  committed. They now use configs and commands that exist. The validation page's
  reproduction also generated 160 atoms instead of 400 and collected the results from
  the pre-rc2 `run_*/run_0000/` layout.
- **Plotting switched notebooks off inline figures.** `StructureAnalyser.plot()`,
  `plot_sq`, `plot_rings`, `plot_pair_panels` and the equilibration plots
  (`convergence_report`, `plot_msd` and the rest) called `matplotlib.use("Agg")`. After
  one call a notebook showed no more figures, `plt.show()` only warning that
  FigureCanvasAgg is non-interactive, and a script lost its interactive backend the same
  way. The analysis plots, `compare_ensembles` included, only write files: they now draw
  on a `matplotlib.figure.Figure` outside pyplot, so they leave the backend and the open
  figures alone, and the files are unchanged. The equilibration plots return pyplot
  figures on the caller's backend, so a notebook shows them inline, including those of
  `convergence_report()` without `output_dir`. Without a display, as on a compute node,
  matplotlib picks Agg by itself.
- **The sdist's tests could not run.** setuptools puts only `test/test*.py` in the sdist,
  so `test/conftest.py` was missing: from an unpacked sdist 45 tests errored for want of
  their fixtures, and the MACE tests, which it skips unless `--run-mace` is given, ran
  and failed. `MANIFEST.in` now adds every module under `test/`. The `package` CI job,
  which ran the checkout's copy of the suite, now runs the sdist's.
- **The torch-sim engine's compiler requirement was undocumented.** torch-sim's
  neighbour list goes through `torch.compile`, which builds kernels with the system C/C++
  compiler, so without one the first relaxation stops with `InvalidCxxCompiler`. The
  installation page, the quickstart, the backends and HPC guides, the README and
  `build_tools/README.md` now say so, and the installation page gives the commands that
  install a compiler.
- **README links that 404 on PyPI.** The links to the licence, `build_tools/` and the
  tutorials were relative, and PyPI resolves them against pypi.org. They now point at
  GitHub, and the `package` job renders the README as PyPI does and fails on a relative
  link (`twine check` does not render Markdown, so it passed them).
- **`draft-pdf.yml` removed.** It built the JOSS draft from `paper/`, which was deleted
  in June, so it could no longer run. The README's package layout no longer lists
  `paper/`.
- **The stage functions ignored `work_dir=`.** `opt_cell.run`, `equilibrate.run`,
  `melt_cell.run`, `quench.run` and `final_opt.run` took the keyword into `**kwargs`
  and wrote their log, trajectory and output structure to the current directory. They
  now write them into `work_dir`, which is created if missing. Without it they write to
  the current directory as before, which is where `MeltQuenchPipeline` and
  `batch_quench` run each stage.
- **Tutorials.** Five notebooks left over from the old numbering (`T1_random_gen`, the
  two in `T2_MQ_via_7_steps`, `T3_mix_random_MQ` and `T4_classical_potential`)
  duplicated Tutorials 3-6 and are removed, with the logs that came with them. Tutorial
  6 had never been run and now ships with its output; its coordination table used a
  3.0 Å cutoff that counted second-shell oxygens (Si 4.6 instead of 4.1) and now
  closes the first shell. Tutorial 7 stopped with a `ZeroDivisionError` (its colour
  scale divided by the number of temperatures minus one, and it had been run with one),
  so its Arrhenius cells never ran. Its trajectory analysis had found nothing anyway:
  `equilibrate.run` wrote the trajectory outside the `work_dir` it was given, and the
  time axis treated frames, which are saved every 100 MD steps, as one step apart. Its
  CLI commands used a `--no-relax` flag that does not exist, a lower-case ensemble
  name, the default 0.5 fs timestep and file names from an older layout. The notebook
  now runs end to end.
- **The `auto-rdf` cutoff could stop inside the first shell.** The first minimum of
  g(r) was the first point past the peak that was below half its height and no higher
  than its neighbours, and in a small cell that can be a flat step or a noise dip on the
  falling side of the peak. The shipped 64-atom a-Si was cut at 2.53 Å, inside its first
  shell, and gave a CN of 3.75 instead of 4.00; the 96-atom a-HfO₂ was cut at 2.31 Å,
  which left out its longer Hf–O bonds (CN 5.47 instead of 5.78). The minimum is now
  read from g(r) averaged over 0.25 Å, and it has to be the lowest point within 0.25 Å
  on either side. Where g(r) is zero over a range, the cutoff goes in the middle of it.
  Cutoffs move outwards, and bonded pairs change most in small cells: a-Si now gets 4.00
  at 2.84 Å, and the Ir coordination of the 24-atom IrO₂ model goes from 4.0 to 5.4, the
  value its README lists. The O–O and cation–cation cutoffs of the non-bonded contacts
  move as well. **Re-run any analysis done with the default cutoff.**
- **Ring statistics counted paths that cross the cell.** The ring search followed bonds
  by atom index and ignored which periodic image a bond reached. So a path that came
  back to another image of its first atom, having crossed the cell, counted as a ring.
  The 8-atom diamond cell gave 100 % 4-rings, and the shipped 48-atom a-SiO₂ gave 84 %
  4-rings; it now has 10 % 3-, 23 % 4-, 45 % 5- and 23 % 6-rings. Each bond now carries
  its cell offset, and a ring has to close on the image it started from, so a structure
  and its supercells give the same distribution. The shipped Sb₂O₃ and Sb₂O₅ ensembles
  (112-120 atoms) change as well; a-Si, a-HfO₂ and the 400-atom a-Ga₂O₃ do not.
  **Re-run ring statistics of small cells.**
- **`--reference` dropped the Si–O bond check.** The analyser names a bond with its
  elements in alphabetical order (`O-Si`). `examples/reference_a_SiO2.yaml` writes
  `Si-O`, so the check found no value and left its row out of the table without saying
  so. A bond, and the two end atoms of an angle, now match in either order. A
  coordination entry is still directional: `Si-O` counts O around Si. A reference
  metric the structures do not have is now listed as `n/a` and counted in the summary,
  instead of being left out. Of the shipped references only a-SiO₂ was affected.
- **Random generation mangled oxoanion compounds.** The radii rules took every nonmetal
  for an anion, including the centre of an oxoanion (P in a phosphate, S in a sulfate, C
  in a carbonate, N in a nitrate, Cl in a perchlorate, I in an iodate) and the H of a
  hydroxide. So P-O was kept 2.46 Å apart against a 1.53 Å bond (S-O 2.27, C-O 2.24,
  N-O 2.29, O-H 2.24 Å), and no generated P, S, C, N or H had an O within bonding
  distance. These centres had no target coordination. Counting S, N, Cl or H as anions in
  the charge balance gave Li+5 in Li2SO4, Ca+10 in CaSO4, Na+9 in NaNO3 and Mg+6 in
  Mg(OH)2, which put sulfates, nitrates and hydroxides in the high-valent-oxide class and
  perchlorates and iodates in the oxyhalide class. Charge balance now decides which
  nonmetals are cations (`radii.cation_nonmetals`). They are the ones the
  `anion_elements` rule promotes, plus C and P. C and P count only when an anion more
  electronegative than them is present and they balance the charge better as cations
  than as C4- or P3-. That test keeps the carbide C of SiOC and SiCN, carbides,
  phosphides and a-C:H as they were. A nonmetal cation bonds to its anions at its
  Shannon cation radius (P-O 1.26, S-O 1.22, C-O 1.06, N-O 1.04, O-H 0.82 Å, P-S 1.61 Å
  in Li3PS4). It targets the ligand count of its oxoanion: 4 in PO4, SO4 and ClO4, 3 in
  CO3, NO3, IO3 and a sulfite, 1 for H. It is solved for its oxidation state, and sized
  as that cation in the density estimate. Sulfate, carbonate, nitrate, perchlorate and
  hydroxide estimates go from 52-72 % to 79-88 % of the crystal density.
  **Behaviour change:** `infer_oxidation_state` now returns the state of a nonmetal
  cation (P +5 in Li3PO4) instead of `None`.
- **Borates and K/Ba silicates placed cations on top of each other.** A metal-metalloid
  pair with Δχ ≥ 1 was classed as an ionic bond even when both are cations of an oxide.
  So Na-B was kept only 0.90 Å apart (Li-B 0.70, K-Si 1.31, Ba-Si 1.29 Å), and the
  coordination-aware placement counted the pair as a bond. `classify_bond(a, b,
  composition)` now applies the compound's roles, and two cations of a compound with
  anions are never an ionic bond. Na-B is 2.16 Å, as Na-Si already was. A nonmetal cation
  and another cation get the right-angle contact across the anion that M-M pairs use.
  Two of the same element (P-P, S-S, C-C) get their two bonds end to end, which is above
  their homonuclear bond, so `--check-dimers` still flags a P-P or S-S bond. None of the
  100 class-benchmark systems changes. The placement still has no seed for a centre (O
  carries no target CN), so a centre starts with about as many O as Si does in an alkali
  silicate (P 2.75 of 4, C 2.05 of 3 on average), and it relies on the relaxation to
  complete the polyhedron.
- **Random generation could not build a-Si:H or a-C:H.** H is on the anion table as the
  H- of LiH, so a-Si:H was classed as a hydride and sized with the Si4+ ionic radius:
  15.1 g/cm³ for Si64H8 against a measured ~2.2 (a-Ge:H 32 g/cm³). a-C:H was a covalent
  carbide with H as its anion, at 3.5 g/cm³ whatever its H content against a measured
  1.2-2.0, and H targeted 6 neighbours. As anions, C and H were kept 2.24 Å from
  everything, so no C-C or C-H bond could be placed, and the placement of both failed
  after four cell expansions. C, Si and Ge with H and nothing else, with at most one H per
  host atom, are now the `hydrogenated_network` class: a-Si:H, a-Ge:H, a-C:H, a-SiC:H,
  a-SiGe:H. The host keeps what it has without H (Cordero radii, packing factor, minimum
  separations and bonds of a-Si, a-C, SiC or SiGe), so the estimate runs into those as the
  H goes to zero. The hosts target 4 bonds and H one, and a network's C gets the
  three-bond floor of Si. H is kept at 0.8 of its bond from a host (C-H 0.86, Si-H
  1.18 Å); two H can share a host (H-H 1.21 Å in a-C:H, 1.67 Å in a-Si:H) but cannot
  form H2. In the density estimate H is sized at 0.90 Å, about 10 Å³ per H, so the density
  falls with the H content: Si64H8 is 2.30 g/cm³, and a-C:H 2.19, 1.84, 1.52 and
  1.24 g/cm³ at 20, 30, 40 and 50 % H. The cells now place at that density with every H
  bonded to a host; a MACE-MPA-0 cell relaxation takes two Si64H8 cells to 2.19 and
  2.22 g/cm³, with every H on one Si. `--check-dimers` no longer flags the C-C bonds and
  CH2 pairs of a-C:H. The real hydrides (LiH, MgH2, NaAlH4, TiH2) and all 100
  class-benchmark systems are unchanged. **Behaviour change:** `infer_oxidation_state`
  returns `None` for these networks (Si50H50 gave Si +1).
- **Random generation could not place cation-rich compounds at their density.** Two
  metals in a compound were kept at least √2 × their bond apart (two octahedra sharing
  an edge) and at least their metallic contact. Both are too far when the anions carry
  more than 6 cations. Li-Li was 2.58 Å in Li3N against 2.11 Å in the crystal, 2.60
  against 2.31 Å in Li2O, and 2.80 against 2.76 Å in Li3OCl. Li2S sat at 2.80 against
  2.85 Å, Ni-Ni at 2.80 against 2.52 Å in Ni80P20, and Fe-Fe at 2.46 against 2.49 Å in
  Fe3C. With every Li treated as a hard sphere, the Li filled 60 % of Li3N and 74 % of
  Li2O, where random placement jams at about 38 %. Strict placement failed for Li3N
  even at 0.6 of its density. The floor now follows the narrowest angle at which the
  anion holds its cations, from the cations' target CNs per anion. With 7-8 cations
  per anion it is 1.155 × the bond (the edge of a cube, Li3OCl). With 9-12 it is 1.0 ×
  the bond (shared faces, Li2O, Li2S, Li3N, Cu2S). The metallic radius, which belongs to
  the neutral atom, drops out of both. Beyond 12 (Fe3C, Ni80P20) the floor is the
  metallic contact. Li-Li is now 1.74 Å in Li3N, 1.84 in Li2O, 2.21 in Li2S and 2.52 in
  Li3OCl. Ni-Ni is 2.11 Å and Fe-Fe 2.14 Å. Li3N, Li2S, Na2S and Cu2S now place at their
  crystal density without the soft-pack fallback, and Li2O does with it. None of the
  100 class-benchmark systems changes, and neither do hydroxides, phosphates, LiPON,
  Li4SiO4 or Mg3N2. The random-generation guide now explains the separations.
- **Minimum separations excluded the contacts of 1 in 8 real inorganic crystals.**
  Measured against the shortest contacts of 30,616 experimentally observed Materials
  Project structures (ICSD-matched, within 25 meV/atom of the hull), 11.9 % of the
  inorganic ones had a floor above one of their own contacts; 5.7 % still do. Bond floors
  were rarely the cause (0.4 % of cation-anion floors sit above the bond). The rules
  written for oxides were.
  - *Anions that must bond.* Same-element anions were always kept at packing distance,
    so the S2 2- of FeS2, the Se chains of Ge20Se80, the C2 2- of CaC2, the N3 - of NaN3,
    the O2 2- of Li2O2 and the I3 - of CsI3 could not be placed (Se-Se 2.77 Å against
    2.34, S-S 2.58 against 2.05-2.16, C-C 2.24 against 1.19). Where the cations, at their
    top states (3 for As, Sb, Bi), cannot reduce every anion to its nominal charge, the
    least electronegative anion now gets its X-X bond at 0.8 of twice the Cordero
    radius (0.7 for C, N, O). Stoichiometric GeSe2, As2S3 and ZnS, doped oxides and
    LiNiO2 are unchanged.
  - *Hydrogen.* Two H+ were kept two O-H bonds apart (1.73 Å), more than the 1.52 Å of a
    water molecule; they now get the right-angle contact across their O (1.23 Å). The H-
    of a hydride was packed as an anion at 2.24 Å, more than TiH2's 2.23 Å and BH4-'s
    1.98 Å; it now stays 1.68 Å from H- (0.8 of the 2.1 Å Switendick limit).
  - *Covalent phosphides.* A metal-P bond with Δχ < 1 used the 2.12 Å P3- radius, which
    put Ni-P at 2.25 Å against 2.2-2.3 Å in Ni2P and Ni80P20. It now takes metallic and
    Cordero radii (Ni-P 1.85, Ga-P 1.94 Å). Ionic phosphides keep P3-.
  - *Nitrate and carbonate.* Their O-O edge (2.17, 2.22 Å) sat under the 2.24 Å O-O
    floor; two O of a trigonal oxoanion are now kept at 0.85 of the edge (1.91, 1.94 Å).
  - *Oxoanion roles.* At the top states Ag+3, Tl+3, Mn+4 and Cr+6, charge balance tied
    or overshot, so Ag2SO4 was an Ag+5 high-valent oxide with its S an anion (S-O 2.27
    Å), and Ag3PO4, Tl3PO4, AgIO3, MnOOH and CrOOH lost their P, I or H cations. A
    nonmetal now becomes the cation when only that role balances exactly with the
    tabulated states. Ag2SO4 is Ag+ and a sulfate (S-O 1.22 Å, estimate 4.58 against
    4.11 g/cm³, crystal 5.45), Ag3PO4 5.53 against 3.44 (crystal 6.37). Tl+ is now in
    the radii table. Where several assignments balance, an oxoanion centre takes its top
    state.
  - `--check-dimers` read the bare element set, so a Li2O cell looked like LiO; it now
    uses the cells' atom counts.

  At 0.85 of the crystal density, strict placement now succeeds for FeS2 and NaN3 (0 of
  3 seeds before), and Ge20Se80 places Se-Se bonds. A MACE-MPA-0 relaxation ends at the
  same energy either way (Ge20Se80; FeS2 with S-S floors of 1.68 to 2.58 Å agree within
  the 0.01-0.03 eV/atom scatter between seeds): the relaxation built the bonds before,
  and the placement now starts with them. In the class benchmark only the
  hydrides (H-H 2.24 → 1.68 Å) and GaP move. The random-generation guide lists what is
  left: bonds between cations (Hg2 2+, Ga-Ga, P-P in P4S3 and P2S6 4-, Ge-Ge in Ge-rich
  glasses, metal clusters), MnP-type phosphides, anion excess hidden by the cation's top
  state (MoS3, CuS), close Cu+ and Li+ contacts, uranyl, and molecular solids, with the
  `--minsep` tables that place them.

## v1.0.0rc3 (2026-09-22)

### Added

- MLIP-optional install: torch is no longer a core dependency, the base
  `pip install` is lightweight (random-gen + analysis + classical potentials),
  and MACE/CHGNet/SevenNet arrive only via extras (`[mace]`, `[chgnet]`,
  `[sevennet]`). With no torch present, `--device auto` resolves to CPU and
  calculator-requiring commands fail fast via `require_backend()` with the
  exact install line. `--list-models` shows every model with installed/missing
  markers.
- Numerical-divergence guard. MD and relaxation now raise a clear
  `DivergenceError` (via `assert_finite`) the moment an energy or force turns
  non-finite (before a NaN/Inf frame reaches disk) with an actionable
  message (the MLIP is out-of-distribution at high T, or the timestep is too
  large). Guards the most common high-T melt-quench failure mode of universal
  MLIPs.
- **`--retry-mode {expand, reduce-minsep, none}`**, placement-stall policy for
  `--random-gen`: `expand` (default; grow the cell 5% per retry, right when the
  density is an estimate), `reduce-minsep` (hold the cell/density *exactly*
  fixed and soften only non-bonded minseps, for fixed-density film / isochoric
  studies), or `none` (no adjustment; a stall raises). Cation–anion bond
  minseps are never reduced.
- Min-CN floor (default). Every atom gets a hard coordination floor (auto
  anions = 2, cations = 3, each capped at the element's target CN) and a
  post-placement `_repair_min_cn()` pass relocates below-floor atoms, cutting
  dangling bonds (IrO₂ dangling-O ~22% → ~3% at placement, < 1% after
  relaxation).
- Frame-level MD resume: `--resume` now continues an interrupted MD stage
  (2–6) from the last frame of its trajectory (momenta carried), on top of the
  existing stage-level skip.
- Oxyhalide material class (e.g. BiOCl, NaTaOCl₄): packing factor
  interpolated by halogen fraction between metal-oxide and halide, with a 10%
  dopant gate so trace halogens (F-doped TiO₂ / FTO) keep their oxide routing.
- Homonuclear dimer detection (`--check-dimers`): flags peroxide-type
  O–O and other same-element close pairs, skipping metal self-pairs when anions
  are present. Plus `--sq` / `--sq-weighting` to expose the direct S(q) method
  on the CLI.
- **`--mq-ensemble`** mode: full melt-quench ensemble in one CLI command. Stages 1-4 from a crystalline input, then N independent quenches via auto-extracted snapshots from the stage-4 trajectory, collected to `final/`.
- **`--hybrid-ensemble`** mode: take a directory of disordered structures and run stages 4-5-6-7 on each.
- **`--rank-from-log`** mode: parse a random-gen log and rank structures by total energy (no calculator re-evaluation needed; works for VASP/CIF outputs that don't carry per-atom energy).
- **`--extract-snapshots`** mode: utility CLI to extract N uniformly-spaced frames from any trajectory file.
- **`--reference YAML`** flag for `--analyse`: validate computed structural metrics against literature ranges defined in a reference YAML; produces a match/concern/fail verdict per metric.
- Polymorphic `--snapshot-dir`: for `--batch-quench`: accepts either a directory of static structures or a single trajectory file (auto-extracts internally).
- SevenNet backend: integrated via the `sevenn` package. Supports the multi-fidelity foundation models (`7net-mf-ompa`, `7net-l3i5`, `7net-omat`, `7net-0`, ...) with automatic `modal` selection for multi-fidelity variants.
- Publication-quality plotting: `--save-pdf` (vector PDF), `--dpi N`, `--show-title`, Okabe-Ito colour-blind-safe palette, clean spines, proper unit symbols (Å, °).
- **`--resume` support for `--random-gen`**: skips completed structures on disk and continues from the first missing index. Validates files are non-empty and ASE-readable. Writes `run_metadata.json` and warns if composition changes between runs.
- Calculator pre-warm for `--random-gen --relax`: model load + first-inference happen once before the loop, so per-structure timing reflects only relax cost, not setup.
- Per-structure wall-time logging in `--random-gen --relax`: each structure's log shows `Wall time: X.XX s (N steps, Y s/step)` for diagnosing slowdowns.

### Fixed

- **Buckingham+Coulomb: Ewald summation replaces the Wolf sum.** The Wolf
  (damped-shifted) Coulomb sum used by `BuckinghamCalculator` was checked
  against a reference Ewald sum on a 576-atom GeO2 melt and found to be ~10 %
  off in forces and ~100 meV/atom off in energy differences at its default
  alpha = 0.2, rc = 10 A, with no setting that fixes it inside a 20 A box. The
  Coulomb term is now a full Ewald sum (real-space over the pair cutoff with
  alpha = 3.5/rc, NumPy reciprocal-space sum, self term); it reproduces the
  NaCl Madelung energy to 4 decimals and a reference Ewald to 0.02 meV/atom.
  Atom-self-image pairs (cutoff > L/2) are now counted. `coulomb_method: wolf`
  keeps the old scheme for comparison.

- Auto-RDF cutoff on unrelaxed structures. `auto_cutoff_rdf` took the first
  bump of g(r) above a fixed threshold as the first peak, which on unrelaxed
  random placements latched onto noise on the rising edge and returned a cutoff
  *below* the bond length (Si–O CN ≈ 0.2 in `--analyse` of raw random-gen
  output). The first peak is now the first local maximum at ≥ 50 % of the
  strongest feature, and the first minimum must be a genuine depletion
  (g ≤ half the peak). Cutoffs on relaxed structures are unchanged; when no
  minimum exists the radii-table cutoff is used with a warning.

- Critical: `batch_quench.py` stage-numbering bug: the dispatch loop used the old 6-stage numbering (`if s==4: quench; s==5: eq_low; s==6: final_opt`) instead of the canonical 7-stage numbering (`s==4: eq_high; s==5: quench; s==6: eq_low; s==7: final_opt`). With the CLI default of `--batch-stages 5 6 7`, this caused the controlled cooling step to be silently skipped, runs did NVT-eq-at-300K + final-opt instead of quench + eq_low + final_opt. **Re-run any batch-quench output produced before this fix if methodology accuracy matters (e.g. publication).** Unknown stage numbers now raise `ValueError` instead of silent skip.
- Resume bug in equilibrate stages (2, 4, 6): the trajectory file and the stage's final-output checkpoint shared the same default name `stage{N}_eq.xyz`. This had two effects: (1) successful runs overwrote the trajectory data with a single-frame final state, losing trajectory history; (2) interrupted runs left a partial trajectory file at the checkpoint location, causing `--resume` to wrongly skip the stage. Fixed by splitting the defaults: trajectory → `stage{N}_eq_traj.xyz`, final output → `stage{N}_eq.xyz`. **Pre-fix `stage{N}_eq.xyz` files are ambiguous and should be deleted before resuming.**
- **`--extract-snapshots` now honours `--format`.** Previously the mode was hardcoded to write extxyz `.xyz` files regardless of the `--format` flag, which silently ignored `--format vasp` and `--format cif`. Now writes the correct format with the correct extension (POSCAR-style with `sort=True` for `vasp`).
- **`--extract-snapshots` count flag unified.** Both `-n` / `--n-structures` (the standard count flag used everywhere else) and the legacy `--n-runs` now control the snapshot count. `--n-runs` is preserved for backwards compatibility with existing scripts.
- Critical: FT structure factor `S(q)` had two errors: (1) `compute_structure_factor` integrated `r·(g−1)·sinc(qr)` instead of the 3D isotropic `r²·(g−1)·sinc(qr)` (one factor of `r` short. (2) The *partial* S(q) used the partner-species density `n_b/V` in the transform prefactor instead of the total number density ρ₀ that the Faber-Ziman definition requires, scaling every partial by `c_b`; since the x-ray/neutron weighted totals are built from these partials, they were off by a composition-dependent factor (exactly 0.5 for a 50/50 binary) with equal scattering lengths the weighted total must equal the unweighted one, and it didn't). Both fixed; the equal-scattering-length identity is now a regression test. `compute_structure_factor_direct` was unaffected by either and remains the recommended method for the FSDP. **Re-generate any S(q) produced via the FT method.**
- Same-element partial `g(r)` was a factor of 2 too low. `_compute_partial_rdf_frame` (used by `plot_rdf_time_windows`) counted undirected same-element pairs (`i<j`) but normalised with the directed pair-density, so A–A partials asymptoted to ~0.5 instead of 1. Now counts both directions, matching `analysis.rdf.compute_rdf`.
- Trajectory-based time axes (and fitted diffusion coefficient) off by the trajectory stride: `compute_msd`/`plot_msd` (and the other trajectory-fed diagnostics (`plot_energy_convergence`, `plot_temperature`, `plot_block_averages`, `plot_rdf_time_windows`, `compute_cn_vs_time`/`plot_cn_vs_time`, `convergence_report`)) assumed one MD step per frame, but AmorphGen writes one frame per `TRAJ_LOG_INTERVAL` (100) steps. The time axis was 100× too short (and `D` 100× too large, which could misclassify a frozen system as liquid); running-average windows were likewise 100× too wide. All now take a `frame_stride` parameter (default `TRAJ_LOG_INTERVAL`). **Behaviour change:** on a *trajectory* input these functions now interpret the frame spacing as `timestep_fs × frame_stride`; a script analysing a non-AmorphGen trajectory that stores every step must pass `frame_stride=1` to keep the old time axis. Log-file inputs (which carry a real time column) are unchanged.
- Melt/quench temperature ramps hardened. The melt ramp used `range()` (crashed on a float `T_step`, and overshot the endpoint on a non-divisible span); the quench ramp used a `while` loop with no guard against a zero or mis-signed `T_step` (infinite loop) and dropped the endpoint on a non-divisible span. Both now use `resolve_ramp`, which infers direction from the endpoints, supports float steps, always lands exactly on `T_end`, and never overshoots.
- Classical calculators + variable-cell now fail clearly: Lennard-Jones and Buckingham implement only energy+forces (no stress), so an NPT stage (or a cell-filter relaxation, including the default `cell_filter='cubic'` of `--random-gen --relax`) used to crash with an opaque ASE `PropertyNotImplementedError`. A capability guard now raises an actionable error up front (use a stress-capable MLIP, or a fixed cell + NVT).
- Melt/quench ramp is validated before any file is touched. The ramp schedule (including the zero-step check) is now resolved *before* `attach_outputs` opens the log/trajectory, so a bad `T_step` raises without first truncating an existing trajectory.
- Diagnostic time axes default to the pipeline timestep. The trajectory diagnostics in `utils.equilibration` defaulted `timestep_fs=1.0` while `DEFAULT_CONFIG` runs at 0.5 fs, giving a 2× time axis (and D/2) on default-config trajectories analysed with library defaults. The default is now sourced from `DEFAULT_CONFIG` and the docstring corrected. Always pass your run's actual timestep if it differs.
- Three neutron scattering lengths corrected. `_NEUTRON_B` (the `weighting="neutron"` table) was checked entry-by-entry against the printed Sears (1992) Table 1. Fifty-two of fifty-five matched; three did not and are now the Sears values: **Cd 5.1 → 4.87**, **W 4.755 → 4.86**, **Au 7.90 → 7.63** fm (2–5% errors). Neutron-weighted S(q) for systems containing these elements changes accordingly; all other elements, and all x-ray/unweighted results, are unaffected. The x-ray form-factor table was likewise spot-checked digit-for-digit against the printed Waasmaier–Kirfel table (N, O, F, Ni, Cu, Zn, Ga, Ge, As); two last-digit transcription differences (Ni b₂, Cu b₁, effect on f(q) ≈ 5×10⁻⁶) were aligned to the print. Both tables are now pinned to their printed sources by a regression test.
- **`--analyse --save-report` no longer aborts when the report's folder doesn't exist yet.** `save_report` now creates the parent directory, matching `--save-plot`. Previously the run crashed with `FileNotFoundError` *after* the structural summary but *before* S(q), the reference validation and the plots were written.
- **`--random-gen --relax` honours `opt: cell_filter` from YAML.** Cell-filter precedence is now CLI > `random_gen:` > explicit `opt:` > `cubic`. The shipped `example_classical.yaml` sets `cell_filter: none` under `opt:` (classical potentials have no stress); previously that was ignored for random-gen, so the new stress guard told users to set a value their YAML already contained. The guard's message now also names where the setting goes (`-C none`, or `cell_filter: none` under `opt:`/`random_gen:`).

### Added

- **`--sq-method {direct,ft}`** for `--analyse --sq` (default `direct`; also `sq_method:` in the YAML `analyse:` block). `direct` is the Debye sum at reciprocal-lattice q-vectors (no real-space truncation; resolves the FSDP; CSV includes `n_per_bin`). `ft` is the Fourier transform of g(r) truncated at L/2, smoother, but it damps and shifts the FSDP (a-Ga₂O₃: first peak 2.09 → 1.59, 2nd/1st ratio 0.84 → 1.17 vs 0.86 measured), so it is offered for comparison with FT-based codes rather than as the default; the CLI prints a truncation note when it is used. Both methods are Faber-Ziman weighted.
- **`--sq-smooth SIGMA_Q`** (and `sigma_q=` on `compute_structure_factor_direct` / `StructureAnalyser.structure_factor_direct`; `sq_smooth:` in YAML). Gaussian re-binning of the direct-method S(q) in q, **weighted by the number of q-vectors per shell**, statistically a wider, softer bin, so it reduces the low-q speckle noise (each reciprocal-lattice vector is one noisy sample; shells hold few of them at low q) without moving peaks. The CLI and plots apply **σ_q = 0.05 by default** (`DEFAULT_SQ_SMOOTH`; pass `--sq-smooth 0` for the raw shell averages), while the library functions default to 0 so API callers get the exact values; the raw values are always kept in the CSV as `s_q_raw`. The S(q) plot's y-axis now starts at 0 (the Faber–Ziman low-q dip below zero is clipped from the plot only). Keep it well below the FSDP width (~0.3 Å⁻¹): on the a-Ga₂O₃ ensemble σ_q = 0.05 halves the noise for a 5% first-peak cost (2nd/1st ratio 0.84 → 0.87 vs 0.86 measured), whereas ≥ 0.12 starts to damp the FSDP the way the FT method does.
- Partial structure factors from the direct method: `compute_structure_factor_direct(..., partials=True)` (and `StructureAnalyser.structure_factor_direct(partials=True)`) returns the Faber–Ziman partials S_ab(q) for every element pair from the same reciprocal-lattice sum as the total, so they resolve the FSDP (the FT partials are L/2-truncated). Per q-vector, S_ab = 1 + (Re⟨F_aF_b*⟩/√(N_aN_b) − δ_ab)/√(c_ac_b) with F_a = Σ_{i∈a} e^{iq·rᵢ}; the weighted sum Σ(2−δ_ab)c_ac_bf_af_bS_ab/⟨f⟩² rebuilds the total to machine precision (tested at 10⁻¹⁴). Enables partial-by-partial comparison with isotope-substitution neutron data (e.g. GeO₂, Salmon et al., Nature 435, 75 (2005)).
- Reference YAMLs: for a-SiO₂, a-GeO₂ and a-HfO₂ added to `examples/` (the a-HfO₂ ranges are deliberately broad, tighten against the model set you compare to).
- Custom-calculator injection into the full pipeline. `MeltQuenchPipeline(..., calc=<ase calculator>)` now runs every stage with a user-supplied ASE calculator, bypassing the `get_calculator()` backend factory (subject to the stress guard above for NPT / cell-filter stages).

### Changed

- Default RDF smearing is now σ = 0.05 Å (was 0, the raw histogram) for `compute_rdf`, `StructureAnalyser.rdf()`, the analysis plots/CSVs and the CLI `--smearing` flag, a single constant, `amorphgen.analysis.rdf.DEFAULT_SMEARING`. This is comparable to thermal/experimental broadening, so simulated g(r) compares naturally with diffraction data: peak *positions* are unchanged, heights drop and widths grow (a-Ga₂O₃ Ga–O peak 7.5 → 5.1, FWHM 0.125 → 0.203 Å). Pass `--smearing 0` / `sigma=0.0` for the raw histogram. **S(q) is unaffected**: both structure-factor methods always transform the raw g(r), since smearing would damp S(q) by exp(−q²σ²/2) (~16% at q = 12 Å⁻¹). Coordination cutoffs (`auto-rdf`) are also unaffected (they use their own histogram).
- X-ray S(q) now uses q-dependent atomic form factors: both `compute_structure_factor` (FT) and `compute_structure_factor_direct` (Debye) weighted x-ray totals with the constant atomic number Z. Real form factors f₀(q) fall off with q at element-specific rates (at q = 2.45 Å⁻¹, f/Z = 0.81 for Ga but 0.71 for O), so constant-Z systematically mis-weights the partials at finite q, for a-Ga₂O₃ it under-weights the Ga–Ga-dominated first peak by ~10%. `weighting="xray"` now uses the Waasmaier–Kirfel (1995) 5-Gaussian f₀(q) (98 elements, H–Cf; new public helper `xray_form_factor(symbol, q)`), with the Faber–Ziman weights and the Debye self-scattering offset evaluated per q. Validated: f₀(0) = Z for every element, and agreement with the International Tables for Crystallography Vol. C Cromer–Mann set to < 0.5% for oxide/semiconductor elements; the FT result was also cross-checked against an independent structure-factor code on the same structures (RMS 0.010, was 0.048 with constant Z). **X-ray S(q) values change** (neutron and unweighted are unaffected): for the PBE0 a-Ga₂O₃ ensemble the direct-method 2nd/1st peak-height ratio moves from 0.94 to 0.83, against 0.86 measured (Liu et al., Adv. Mater. 2023).
- Material classification expanded to 20 class-aware packing regimes, each
  drawing radii from the right source (Shannon ionic / Cordero covalent /
  Goldschmidt metallic) so a bare composition auto-derives a physical density
  and minseps. Adds a joint charge-balance oxidation-state solver for mixed
  cation/anion compounds and a high-valent d⁰ → CN=6 override; boride and
  oxyhalide packing factors calibrated against crystal densities.
- **`amorphgen.analysis`** package now exports `rank_from_log`, `format_log_ranking`, `validate_against_reference`, and `format_validation_report` (previously only `StructureAnalyser`).
- CLI help reorganised into argument groups (modes / calculator / optimisation / pipeline / random-gen / batch-quench / batch-opt / analyse) for readability. All flags continue to work; only the help-text layout changed.
- Default MD timestep in `DEFAULT_CONFIG` is now **0.5 fs** (was 1.0 fs). Safer for heavy elements and unusual chemistries. Shipped example YAMLs explicitly set 1.0 fs which is fine for typical oxides with chgnet/MACE foundation models.
- **`make_cubic` reshape moved from start of stage 3 (melt) to start of stage 4 (eq_high).** Reshaping a fully molten liquid is benign (atoms diffuse and lose memory of the deformation in <1 ps); reshaping a still-crystalline structure at the start of stage 3 caused a small unphysical jolt at low T. The flag is now read from the `eq_high:` block, falling back to `melt.make_cubic` for one release as a backwards-compat bridge. Default behaviour is unchanged (cubic reshape on by default).

## v1.0.0rc2 (2026-05-22)

### Changed (breaking)

- **`--random-gen` output layout.** Initial structures are now written to
  `<work_dir>/random_initial/` and relaxed structures to
  `<work_dir>/random_opt/` (was: both flat in `<work_dir>/`). This makes
  `amorphgen --analyse --input-dir <work_dir>/random_opt/` work without
  any `*_opt.vasp` filtering. The per-structure `random_NNNN_opt.log`
  file moved into `random_opt/` alongside its structure.
- Default analysis cutoff changed from `"auto"` (minsep-based) to
  `"auto-rdf"` (first-RDF-minimum). This is the standard convention in
  neutron-diffraction analysis of glasses, and avoids systematically
  under-counting coordination for materials with broad first-shell
  distributions.
- **`--default-dtype` default** changed from `"float64"` to `"auto"`,
  which resolves per-backend: `float32` for CHGNet (its only supported
  dtype) and classical potentials; `float64` for MACE and SevenNet.
  Previously, users running CHGNet had to remember to pass
  `--default-dtype float32` explicitly, otherwise the run crashed with
  ``NotImplementedError`` from `_load_chgnet`. Explicit `float32` or
  `float64` flags continue to work as before.
- **`--dtype` is the new short form** of `--default-dtype`.
  ``--default-dtype`` is still accepted as a legacy alias, so existing
  scripts and YAML configs (which use the underlying ``default_dtype``
  key) are unaffected.
- Single-snapshot `--batch-quench` / `--hybrid-ensemble` runs
  no longer nest an extra ``run_0000/`` subdirectory. When the work-dir
  contains exactly one snapshot (typical of SLURM array workflows where
  each task processes a single input), outputs land directly under
  ``work_dir/`` instead of ``work_dir/run_0000/``. Multi-snapshot runs
  still write to ``work_dir/run_NNNN/`` per run.
  - Old layout: ``hybrid_runs/task_0000/run_0000/final_amorphous.xyz``
  - New layout: ``hybrid_runs/task_0000/final_amorphous.xyz``

### Added

- **`weighting` parameter on `structure_factor()`**: ``"unweighted"``
  (default, current behaviour, a single FFT of the all-atom g(r)).
- **`amorphgen.analysis.compare_ensembles()`** and `EnsembleSpec`:
  multi-ensemble overlay plots (RDF, coordination, bond angles, density)
  with one call. Used by the new Validation docs page.
- Per-structure density violin: in `--analyse --save-plot`: new
  `analysis_density.{png,pdf,csv}` output alongside the existing RDF /
  CN / angles plots.
- Validation docs page (`/validation/`) with four sub-tabs
  (a-Ga₂O₃, a-SiO₂, a-HfO₂, a-Si). Each tab includes results-vs-reference
  table, structure render, validation figure, and reproduce-it
  commands.

### Fixed

- Spurious M-M-M triplets in bond-angle analysis of binary oxides.
  In a multi-element compound with at least one ionic pair (e.g. HfO₂),
  same-element metallic pairs (Hf-Hf) are second-shell contacts
  mediated by the anion, not real first-shell bonds; they are now
  excluded from `compute_all_angles`. Pure-metal alloy systems
  (NiTi, CuZr) keep their X-X first-shell bonds as before.
- Per-structure E/atom column: in `--analyse --per-structure` was
  always `N/A` for structure files that don't carry energy in their
  header (VASP, CIF). The analyser now falls back to parsing the
  sibling `random_gen.log`.
