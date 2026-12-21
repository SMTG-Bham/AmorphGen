<p align="center">
  <img src="https://raw.githubusercontent.com/SMTG-Bham/AmorphGen/main/docs/_static/logo_hero.png" alt="AmorphGen" width="500">
</p>

<p align="center">
  <a href="https://github.com/SMTG-Bham/AmorphGen/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/SMTG-Bham/AmorphGen/test.yml?branch=main&label=CI" alt="CI"></a>
  <a href="https://smtg-bham.github.io/AmorphGen/"><img src="https://img.shields.io/badge/docs-online-blue" alt="Docs"></a>
  <a href="https://github.com/SMTG-Bham/AmorphGen/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://pypi.org/project/amorphgen/"><img src="https://img.shields.io/pypi/v/amorphgen?label=PyPI" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.24207926"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24207926.svg" alt="DOI"></a>
  <a href="https://arxiv.org/abs/2611.29539"><img src="https://img.shields.io/badge/arXiv-2611.29539-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center">
  <strong>AmorphGen: Amorphous structure generation via melt-quench MD and random placement.</strong>
</p>

<p align="center">
  Documentation: <a href="https://smtg-bham.github.io/AmorphGen/">smtg-bham.github.io/AmorphGen</a>
</p>

---

<details>
<summary><h2>Pipeline overview</h2></summary>

AmorphGen exposes three workflows. Pick the one that matches your starting point:

| # | Workflow | CLI flag | Starting point |
|---|----------|----------|----------------|
| 1 | **Random generation** | `--random-gen` | Composition only |
| 2 | **Melt-quench (MQ)** | (default) or `--mq-ensemble` | Crystalline input |
| 3 | **Hybrid** | `--hybrid-ensemble` | Directory of disordered structures |

### 1. Random generation (`--random-gen`)

```
Composition  (e.g. "In2O3*16"  or  In=32,O=48)
                           │
   ┌───────────────────────▼────────────────────────┐
   │     Auto-derive  minsep, density, target CN    │
   └───────────────────────┬────────────────────────┘
   ┌───────────────────────▼────────────────────────┐
   │                   Random atoms                 │
   └───────────────────────┬────────────────────────┘
   ┌───────────────────────▼────────────────────────┐
   │          Optional relax  (--relax)             │
   └───────────────────────┬────────────────────────┘
       N amorphous structures  (.xyz / .vasp / .cif)

```

### 2. Melt-quench (MQ)

```
Crystalline input  (POSCAR / .xyz / .cif / .extxyz)
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 1  Structure optimisation               │
   │           optimizer + cell_filter              │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 2  Pre-melt equilibration at T-low      │
   │           NVT/NPT                              │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 3  Melt  –  NPT/NVT heat ramp           │
   │           T-low → T_melt                       │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 4  High-T equilibration   T_melt        │
   │           NVT/NPT                              │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 5  Quench  –  NVT cooling ramp          │
   │           T_melt → T-low                       │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 6  Low-T equilibration   T-low          │
   │           NVT/NPT                              │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 7  Final optimisation (amorphous)       │
   │           optimizer + cell_filter              │
   └─────┬──────────────────────────────────────────┘
         │
   stage7_opt.cif  +  stage7_opt.xyz
```

> `--mq-ensemble` extends MQ: stages 1–4 run once, then up to N separate quenches (stages 5–6–7) are launched from snapshots of the stage-4 trajectory.

The default `--select decorrelated` chooses burn-in and spacing from scalar
autocorrelation and per-species diffusion, and writes
`snapshot_sampling.{txt,json}` with an estimated effective independent
snapshot count. A short or slowly diffusing trajectory can yield fewer than
N snapshots; the default 10 ps hold is not extended automatically. The count
is a sampling diagnostic, not proof of equilibrium or final-glass independence.
See the [sampling guide](https://smtg-bham.github.io/AmorphGen/guides/mq-ensemble.html#burn-in-spacing-and-effective-snapshot-count)
for details and the explicit legacy `--select uniform` / `--select last` modes.

It also writes `melt_memory.{txt,csv,json}` before the quenches, reporting
how much of the initially ordered atom population is still ordered after
heating and in each high-temperature snapshot. This endpoint comparison
cannot distinguish uninterrupted survival from melting and recrystallisation.
See the [MQ-ensemble guide](https://smtg-bham.github.io/AmorphGen/guides/mq-ensemble.html#how-much-starting-crystal-survives-the-melt)
for the definition and order-threshold settings.

### 3. Hybrid: random → MQ stages 4-7 (`--hybrid-ensemble`)

```
Directory of disordered structures  (e.g. --random-gen outputs)
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 4  High-T equilibration   T_melt        │
   │           NVT/NPT                              │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 5  Quench  –  NVT cooling ramp          │
   │           T_melt → T-low                       │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 6  Low-T equilibration   T-low          │
   └─────┬──────────────────────────────────────────┘
         │
   ┌─────▼──────────────────────────────────────────┐
   │  Stage 7  Final optimisation (amorphous)       │
   └─────┬──────────────────────────────────────────┘
         │
   N amorphous structures  (one per input)
```

> Hybrid is cheaper than full MQ: it skips the slow heat ramp (Stage 3) by starting from a disordered structure.

</details>

---

<details>
<summary><h2>Supported backends</h2></summary>

AmorphGen supports multiple calculator backends:

| Backend | Install | Model name(s) |
|---------|---------|----------------|
| **MACE** | `pip install "amorphgen[mace]"` | `mace-mpa-0`, `mace-mpa-0-medium`, `mace-omat-0-medium`, ... (20+ variants) |
| **TurboMACE** | `pip install "amorphgen[turbomace]"` | `turbomace`, with an exported MACE model via `--model-path potential.tmace` |
| **CHGNet** | `pip install "amorphgen[chgnet]"` | `chgnet` |
| **SevenNet** | `pip install "amorphgen[sevennet]"` | `sevennet`, `7net-mf-ompa`, `7net-l3i5`, `7net-omat`, `7net-0`, ... |
| **Classical** | built-in (no extra install) | `lennard-jones`, `buckingham` |
| **ACE** | `pip install "amorphgen[ace]"` | `ace`, with a pacemaker `.yaml` / `.yace` / `.ace` file via `--model-path` |
| **LAMMPS** | `pip install "amorphgen[lammps]"` | `lammps`, with any pair style via `--pair-style` / `--pair-coeff` |

Only install the backend(s) you need. Classical potentials (Lennard-Jones, Buckingham+Coulomb) are built-in and require no GPU. Use `amorphgen --list-models` to see all available models.

**Model, accelerator and engine.** Three settings decide how a run is carried out, and each can be changed without the other two:

| Setting | Flag | What it chooses | Values |
|---------|------|-----------------|--------|
| Model | `--model`, `--model-path` | The potential: which energies and forces the run uses | any backend in the table above |
| Accelerator | `--accelerator` | The program that evaluates a MACE model | `none` (mace-torch, default), `turbomace`, `symmetrix-xl`, `auto` |
| Engine | `--engine` | How the structures are run | `ase` (default, one at a time), `torchsim` (many in one batched call) |

TurboMACE and Symmetrix-XL are accelerators, not models: each converts a MACE model once, is checked against mace-torch, and returns the same energies and forces faster. TurboMACE runs on Linux and macOS (CPU, NVIDIA GPU, Apple GPU); Symmetrix-XL runs under Linux, on NVIDIA GPUs. See the [accelerator guide](https://smtg-bham.github.io/AmorphGen/guides/accelerator.html).

For a MACE foundation model, install `amorphgen[mace,turbomace]` and run
`amorphgen POSCAR --model mace-mpa-0 --accelerator turbomace --device cpu`.
AmorphGen exports the checkpoint once and caches it for later runs. A file that is already exported is used directly with `--model-path potential.tmace`.

For ensembles on a GPU there is a second execution engine, [torch-sim](https://github.com/torchsim/torch-sim), selected with `--engine torchsim`. It relaxes structures in batches and supports NVT annealing and quenching in the hybrid workflow. Batch sizes adapt to available memory. It works with MACE, TurboMACE, SevenNet, Lennard-Jones and Buckingham. It needs Python 3.12+, the `[torchsim]` extra and a C/C++ compiler, and writes the same files as the ASE engine. See the [backends guide](https://smtg-bham.github.io/AmorphGen/guides/backends.html) for details.

> **ASE pass-through.** AmorphGen wraps each backend's upstream ASE calculator without modifying unit conventions, stress signs, or PBC handling; energies (eV), forces (eV/Å), stress (eV/Å³), and `atoms.pbc` are inherited directly from the upstream MLIP package. See [docs/guides/backends](https://smtg-bham.github.io/AmorphGen/guides/backends.html) for details.

### MLIP failure checks

MD and relaxation (ASE, torch-sim, and random-gen relaxation) stop on NaN/Inf,
close contacts, abrupt energy changes, or temperature/volume runaway before
saving invalid results. Configure the limits with the top-level `safety` YAML
block. Optional `repulsive_core` and `safety.reference` settings add short-range
repulsion and periodic checks against an independent model. See the
[YAML configuration guide](https://smtg-bham.github.io/AmorphGen/guides/yaml-config.html#mlip-failure-checks-and-optional-stabilisation)
for defaults, units, and examples.

</details>

---

<details>
<summary><h2>Installation</h2></summary>

AmorphGen requires Python 3.10+ and supports Linux and macOS. Windows is not supported natively; use [WSL](https://learn.microsoft.com/windows/wsl/) instead.

| Task | Install from a checkout |
|---|---|
| Random generation, structure analysis and classical LJ/Buckingham pipelines | `pip install -e .` (no PyTorch) |
| MLIP relaxation and melt-quench MD | `pip install -e ".[mace]"` or `pip install -e ".[chgnet]"` |
| MACE + CHGNet | `pip install -e ".[all]"` |
| Batched relaxation and hybrid MD (`--engine torchsim`) | `pip install -e ".[mace,torchsim]"` (Python 3.12+, a C/C++ compiler, CUDA or CPU; no Apple MPS) |
| Relaxation and MD with a TurboMACE `.tmace` file | `pip install -e ".[turbomace]"` (add `torchsim` for batched runs) |
| Faster MACE on a GPU (`--accelerator symmetrix-xl`) | `pip install -e ".[symmetrix-xl]"` (Linux x86-64) plus a Symmetrix-XL GPU backend package |
| Faster random generation | add `numba` to the extras, e.g. `pip install -e ".[numba]"` |
| A published ACE potential or LAMMPS pair style | `pip install -e ".[ace]"` (Linux x86_64 wheels, Python 3.10-3.13) or `pip install -e ".[lammps]"` |

Install from source:

```bash
git clone https://github.com/SMTG-Bham/AmorphGen.git
cd AmorphGen
pip install -e ".[mace,chgnet]"      # example: MACE + CHGNet
# For development instead: pip install -e ".[all,dev,docs]"
```

Conda can keep the installation isolated. The environment files in [`build_tools/`](https://github.com/SMTG-Bham/AmorphGen/tree/main/build_tools) create the environment and install the clone into it in editable mode in one step, with MACE + CHGNet (`environment.yml`) or, for development, with the torch-sim engine, pytest and the docs toolchain as well (`environment_dev.yml`):

```bash
git clone https://github.com/SMTG-Bham/AmorphGen.git
cd AmorphGen
conda env create -f build_tools/environment.yml       # or build_tools/environment_dev.yml
conda activate amorphgen                               # or amorphgen-dev
```

For PyPI installation, separate backend environments and compiler setup, see the
[installation guide](https://smtg-bham.github.io/AmorphGen/getting-started/installation.html).

> **MLIPs are optional.** The base package is deliberately torch-free.
> Install an MLIP extra only when you need MACE/CHGNet/SevenNet relaxation
> or melt-quench MD; with no torch present, `--device auto` resolves to CPU,
> and commands requesting an unavailable MLIP backend show its install command.
> `amorphgen --list-models` shows every model with installed/missing markers.

> **SevenNet needs its own environment.** SevenNet depends on `e3nn>=0.5`,
> while MACE foundation-model files (`mace-mpa-0`, ...) were pickled with
> `e3nn==0.4.x` and fail to load against the newer e3nn. The `[all]` extra
> therefore intentionally **excludes** SevenNet. To use SevenNet, create a
> separate conda env:
> ```bash
> conda create -n amorphgen-sevennet python=3.11
> conda activate amorphgen-sevennet
> pip install -e ".[sevennet,chgnet]"
> ```
> The `[full]` extra installs MACE+CHGNet+SevenNet in one env but loading
> MACE foundation models may fail. Prefer separate environments for these backends.

> **GPU recommended for MLIP MD.** Use `--device cuda` or `"device": "auto"`.
> Device auto-detection only runs when a job starts. On a login node with no GPU, no device message will appear until a stage is launched.

</details>

---

<details>
<summary><h2>Quick start</h2></summary>

### Command line

```bash
# -- Random generation (no crystal input needed) --
# Generate 10 random In2O3 structures (80 atoms each) and relax with MACE
amorphgen --random-gen --composition "In2O3*16" -n 10 --relax --device cpu

# Same thing with explicit atom counts
amorphgen --random-gen --composition In=32,O=48 -n 10 --relax --device cpu

# -- Melt-quench pipeline (from crystalline input) --
# Full 7-stage pipeline with MACE (default)
amorphgen POSCAR --device cuda

# Use CHGNet 
amorphgen POSCAR --model chgnet --device cpu

# List all available models
amorphgen --list-models

# -- Ensembles on a GPU with the torch-sim engine (pip install -e ".[mace,torchsim]") --
# Generate 50 structures and relax them in batches
amorphgen --random-gen --composition "GeO2*192" -n 50 --relax \
    --model mace-mpa-0 --device cuda --engine torchsim -o geo2_seeds/

# Anneal, quench and relax the whole ensemble together (stages 4-7, NVT)
amorphgen --hybrid-ensemble --input-dir geo2_seeds/random_opt/ \
    --model mace-mpa-0 --device cuda --engine torchsim \
    -o geo2_hybrid/ --resume
```

> **`--composition` accepts two formats:**
> - Formula: `In2O3*16` (16 formula units = 80 atoms)
> - Atom counts: `In=32,O=48` (explicit)
>
> Typical sizes: 40-100 atoms for random generation, 100-500 for melt-quench.

### Python API

```python
from amorphgen import MeltQuenchPipeline

# MACE (default)
pipe = MeltQuenchPipeline(
    input_file="POSCAR",
    work_dir="InO_run",
    cfg_override={
        "model":  "mace-mpa-0",
        "device": "cuda",
    },
)
atoms = pipe.run()                  # all 7 stages

# CHGNet
pipe = MeltQuenchPipeline(
    input_file="POSCAR",
    cfg_override={"model": "chgnet"},
)

# SevenNet
pipe = MeltQuenchPipeline(
    input_file="POSCAR",
    cfg_override={"model": "7net-mf-ompa"},
)

# Custom fine-tuned MACE model
pipe = MeltQuenchPipeline(
    input_file="POSCAR",
    cfg_override={"model_path": "/data/models/InO_finetuned.model"},
)

# ACE potential file (pacemaker) or a LAMMPS pair style
pipe = MeltQuenchPipeline(
    input_file="POSCAR",
    cfg_override={"model": "ace", "model_path": "output_potential.yaml"},
)
pipe = MeltQuenchPipeline(
    input_file="POSCAR",
    cfg_override={"model": "lammps", "lammps_params": {
        "pair_style": "tersoff", "pair_coeff": "* * SiC.tersoff Si C"}},
)

# Run specific stages
pipe.run(stages=[5, 6, 7], input_file="stage4_eq.xyz")
```

</details>

---

<details>
<summary><h2>YAML configuration</h2></summary>

Add `seed: 42` at the top level (or `--seed 42` on the command line) to make a
run reproducible: it seeds the random placement and the velocity initialisation
and thermostat noise of every MD stage. Reproducibility also depends on the
backend, hardware and package versions.
GPU calculations and interrupted/resumed MD runs need not reproduce the exact
trajectory of an uninterrupted run.

Instead of passing many CLI flags, you can define settings in a YAML file:

```yaml
# config.yaml
model: mace-mpa-0
device: cuda
default_dtype: float64

opt:
  fmax: 0.01
  max_steps: 1000
  optimizer: LBFGS

melt:
  T_start: 300
  T_end: 3000
  T_step: 100

quench:
  T_start: 3000
  T_end: 300
  T_step: -100
  steps_per_T: 2000
```

```bash
# Use YAML config
amorphgen POSCAR --config config.yaml

# CLI args override YAML values
amorphgen POSCAR --config config.yaml --fmax 0.05 --device cpu
```

```python
from amorphgen.configs import load_yaml_config
from amorphgen import MeltQuenchPipeline

cfg = load_yaml_config("config.yaml")
pipe = MeltQuenchPipeline(input_file="POSCAR", cfg_override=cfg)
atoms = pipe.run()
```

Precedence: **CLI arguments > YAML config > built-in defaults**.

YAML also supports random generation settings:

```yaml
# random_gen_config.yaml
model: chgnet
device: cpu
default_dtype: float32

opt:
  fmax: 0.05
  max_steps: 500
  cell_filter: cubic

random_gen:
  composition:
    Si: 16
    O: 32
  n_structures: 5
  target_density: 2.2
  target_cn:
    Si: 4
    O: 2
  output_format: vasp
```

```bash
amorphgen --random-gen --config random_gen_config.yaml --work-dir SiO2_sc
amorphgen --batch-opt --input-dir SiO2_sc/random_initial --work-dir SiO2_sc_opt --config random_gen_config.yaml
```

See [example_config.yaml](https://github.com/SMTG-Bham/AmorphGen/blob/main/amorphgen/configs/example_config.yaml) for annotated
configuration options.

</details>

---

<details>
<summary><h2>Random structure generation</h2></summary>

Generate random amorphous starting structures:

```bash
# Generate 20 random In₂O₃ structures (80 atoms each)
amorphgen --random-gen \
    --composition "In2O3*16" \
    --n-structures 20 \
    --work-dir In2O3_structures/

# Same with explicit atom counts and target density of 5.5 g/cm3
amorphgen --random-gen \
    --composition In=32,O=48 \
    --target-density 5.5 \
    --n-structures 20 \
    --work-dir In2O3_structures/

# Generate 10 random TiO2 and relax with MACE-MPA-0 (LBFGS; FIRE is the robust alternative) to 0.05 eV/Å on CPU; write cif files to random_structures/
amorphgen --random-gen \
    --composition "TiO2*16" \
    --n-structures 10 \
    --relax --model mace-mpa-0 \
    --optimizer LBFGS --fmax 0.05 \
    --device cpu --format cif \
    --work-dir TiO2_structures/

# Generate 10 random TiO2 at 3.5 g/cm³ and relax them with MACE-MPA-0 with --cell-filter none keeps the cubic cell fixed.
amorphgen --random-gen \
    --composition "TiO2*16" \
    --target-density 3.5 \
    --n-structures 10 \
    --relax --model mace-mpa-0 \
    --cell-filter none \
    --optimizer LBFGS --fmax 0.05 \
    --device cpu --format cif \
    --work-dir TiO2_structures/

# Resume after interruption (skips completed structures)
amorphgen --random-gen \
    --composition "Ga2O3*80" -n 20 \
    --relax --device cuda --format vasp --resume
```

```python
from amorphgen import generate_random, batch_random

# Single structure
atoms = generate_random({"In": 16, "O": 24})

# Batch generation
batch_random(
    composition={"In": 32, "O": 48},   # atom counts (Python API always uses dict)
    n_structures=20,
    output_dir="random_structures",
)
```

### Two-step workflow: generate then optimise separately

You can decouple generation and optimisation into separate steps.
This gives more control over optimisation settings (optimizer, cell filter,
precision, convergence) and lets you inspect structures before committing
to expensive relaxation.

**Step 1: Generate (default, no relaxation):**

```bash
amorphgen --random-gen \
    --composition Ga=16,O=24 \
    --n-structures 5 \
    --work-dir random_Ga2O3
```

```python
from amorphgen.pipeline.random_gen import batch_random

paths = batch_random(
    composition={"Ga": 16, "O": 24},
    n_structures=5,
    output_dir="random_Ga2O3",
    relax=False,
    seed=42,
)
```

**Step 2: Batch optimise:**

`--random-gen` writes the generated structures to `<work-dir>/random_initial/`
(and, with `--relax`, the relaxed ones to `<work-dir>/random_opt/`), so point
`--input-dir` at that subdirectory:

```bash
amorphgen --batch-opt \
    --input-dir random_Ga2O3/random_initial \
    --work-dir random_Ga2O3_opt \
    --model mace-mpa-0 --device cpu --fmax 0.01
```

```python
from amorphgen.pipeline.opt_cell import batch_optimize
from amorphgen.utils import get_calculator

calc = get_calculator(model="mace-mpa-0", device="cpu", default_dtype="float64")

batch_optimize(
    input_dir="random_Ga2O3/random_initial",
    output_dir="random_Ga2O3_opt",
    calc=calc,
)
```

The `--batch-opt` mode uses the full `opt_cell.run()` under the hood, giving
you proper logging, trajectory files, configurable optimizer/cell filter,
and configurable precision (`auto` by default).

### Coordination-aware placement

Set `--target-cn` to choose the coordination targets used during placement. New
atoms are biased toward existing under-coordinated sites, and placements that
exceed the allowed coordination (target plus tolerance) are rejected:

```bash
# Coordination-aware placement: atoms placed near under-coordinated sites
amorphgen --random-gen \
    --composition "SiO2*16" \
    --target-density 2.2 \
    --target-cn Si=4,O=2 \
    --work-dir random_SiO2

# With explicit bonding shell distances
amorphgen --random-gen \
    --composition Li=16,Zr=8,Cl=48 \
    --target-cn Zr=6,Li=6 \
    --dmax Zr-Cl=3.2,Li-Cl=3.2 \
    --work-dir random_Li2ZrCl6
```

```python
from amorphgen.pipeline.random_gen import generate_random

atoms = generate_random(
    composition={"Si": 16, "O": 32},
    target_density=2.2,
    target_cn={"Si": 4, "O": 2},
    seed=42,
)
```

Coordination-aware placement biases the initial structure toward the requested coordination; it does not guarantee every atom reaches its target CN. Check the generated and relaxed structures with `--analyse`. Disable coordination-aware placement with `--no-sc` (legacy flag name; the placement is enabled by default whenever `--target-cn` is set or auto-detected).

</details>

---

<details>
<summary><h2>Structure analysis</h2></summary>

`--analyse` takes a directory of structures (xyz, extxyz, cif, vasp) and reports
density, bond lengths, coordination numbers, bond angles and partial RDFs. The
same run can add the structure factor, ring statistics, polyhedral connectivity,
Voronoi indices, a close-contact check and a validation against literature
ranges. Optional descriptors add crystal-like order and ordered cluster sizes,
void distributions, oxygen speciation,
stress-derived elastic moduli and harmonic vibrational DOS. EXAFS options add
first-shell distance cumulants, a harmonic-fit bias check and ensemble-averaged
FEFF spectra. Every quantity that is plotted is also written as a CSV.

```bash
# Summary to the terminal
amorphgen --analyse --input-dir optimised_structures/

# Report + figures (RDF, coordination, angles, density) + CSVs
amorphgen --analyse --input-dir optimised_structures/ \
    --save-report report.txt --save-plot plots/

# Declare precision targets and estimate how many more structures are needed
amorphgen --analyse --input-dir optimised_structures/ --convergence \
    --tolerance density=0.02 --tolerance coordination.Si-O=0.05 \
    --save-report convergence.txt --save-plot convergence/

# Neutron S(q) by the direct (Debye) method, with ring statistics,
# corner/edge-sharing analysis and Voronoi indices for Ge
amorphgen --analyse --input-dir optimised_structures/ \
    --sq --sq-weighting neutron --rings --connectivity --voronoi Ge \
    --save-report report.txt --save-plot plots/

# Compare with literature ranges. The reference files are installed with the package
# (a-Ga2O3, a-TiO2, a-InGaZnO4, a-SiO2, a-GeO2, a-As); list them with --list-references
amorphgen --analyse --input-dir optimised_structures/ \
    --reference a-GeO2

# Plot X-ray S(q) by Fourier transform of g(r) 
amorphgen --analyse --input-dir optimised_structures/ \
    --sq --sq-weighting xray --sq-method ft --save-plot plots/

# Plot X-ray total correlation function T(r) 
amorphgen --analyse --input-dir optimised_structures/ \
    --tr --sq-weighting xray --save-plot plots/

# Free-space sampling and oxygen connectivity, without a calculator
amorphgen --analyse --input-dir silica/ --voids --oxygen-speciation \
    --network-formers Si --save-plot descriptors/

# Crystal-like order in a phase-change ensemble
amorphgen --analyse --input-dir gete_mq/final/ --bond-order \
    --order-cutoff 3.5 \
    --qbar6-threshold 0.3 --order-min-neighbors 4 \
    --save-report gete_report.txt --save-plot gete_plots/

# Elastic response and harmonic cell modes, using the selected MLIP
amorphgen --analyse --input-dir relaxed_silica/ --elastic --vdos \
    --model mace-mpa-0 --save-plot descriptors/ --save-report descriptors.txt

# EXAFS: Ga-O first-shell cumulants and the bias of a Gaussian fit to them
amorphgen --analyse --input-dir optimised_structures/ \
    --exafs Ga-O --harmonic-fit Ga-O --save-plot exafs/

# FEFF spectra for three edges: write, run, average and plot (FEFF is external)
amorphgen --analyse --input-dir optimised_structures/ \
    --feff-write feff --feff-absorber In,Ga,Zn --feff-run \
    --feff-executable /path/to/feff8l --feff-workers 8 --save-plot exafs/
```

Notes on the options:

- `--convergence` adds uncertainty-versus-ensemble-size planning curves and
  JSON/CSV exports. Repeat `--tolerance NAME=VALUE` to declare absolute
  confidence half-widths in descriptor units (density in g/cm³, coordination
  in neighbours). Curves use full-ensemble variance and are independent of
  input order. Estimated additional counts assume independent structures
  with unchanged variance; see the [convergence guide](https://smtg-bham.github.io/AmorphGen/guides/analysis.html#declared-tolerances-and-ensemble-convergence).
- `--random-gen --relax --engine torchsim --until-converged` generates batches
  until every predeclared bounded descriptor reaches its precision target.
  Empirical Bernstein confidence sequences with alpha spending make these
  repeated stopping checks statistically valid under the recorded sampling
  assumptions. A resource cap exits with code 2 when precision remains unmet.
  The analysis planning curves above do not provide this stopping guarantee;
  see [sequential generation](https://smtg-bham.github.io/AmorphGen/guides/sequential-generation.html)
  and the [complete example](https://github.com/SMTG-Bham/AmorphGen/blob/main/examples/until_converged.yaml).
- `--sq` computes S(q) at the reciprocal-lattice q-vectors of each cell, so the
  first sharp diffraction peak is resolved without the truncation of a Fourier
  transform of g(r). Weighting is `xray` (q-dependent Waasmaier–Kirfel form
  factors), `neutron` (Sears scattering lengths) or `unweighted`; `--sq-method ft`
  gives the g(r) transform for comparison. `--sq-partials` adds the Faber-Ziman
  partials S_ab(q) of every element pair to the CSV and a second plot. 
- `--pair-panels` draws each element pair in its own panel, for g(r) and for
  the S(q) partials, which is easier to read than one axis for a four-element
  system like IGZO.
- `--rings` counts the shortest ring per network edge, with the network former
  (Si, Ge, ...) as nodes; `--rings Ge-O` sets the pair explicitly.
  `--ring-max-size` sets the search limit (12 by default), and `--ring-cutoff`
  sets a separate bond cutoff. Reports include size summaries and unresolved
  edges; counts are edge observations, not unique rings. `--save-plot` adds
  full JSON and per-structure CSVs.
- `--connectivity` reports corner-, edge- and face-sharing between cation-centred
  polyhedra and the fraction of cations in edge-sharing pairs, which separates a
  corner-sharing network glass from a random packing with the same coordination.
- `--check-dimers` flags unphysical close contacts (O–O peroxide, N–N) per structure.
- `--bond-order` reports per-atom Steinhardt q6 and Lechner–Dellago q̄6,
  ordered atom fractions and the largest connected ordered cluster, including
  periodic connections. `--order-cutoff` selects the neighbour shell, defaulting
  to `--cutoff`. The 3.5 Å example isolates the first shell of ideal rocksalt
  GeTe with lattice constant 6 Å; calibrate it for your structures. The default
  q̄6 threshold (0.3) and minimum neighbour count (4) need calibration against
  crystal and liquid references for the material; they do not identify a phase.
  `--save-plot` exports JSON, per-structure and per-atom CSVs, and a figure.
- `--voids` samples periodic point clearance using configurable atomic radii;
  it reports clearance quantiles and accessible volume. `--void-probe-radii
  0 0.5 1.0` adds a probe-radius curve from the same samples, with sampling
  errors, a plot and CSV. This describes local free space, not connected pores.
  `--oxygen-speciation` counts each oxygen's selected network-former neighbours.
- `--elastic` computes the stiffness tensor and Voigt/Reuss/Hill moduli from
  stresses; `--elastic-relax` adds fixed-cell atomic relaxation. `--vdos` uses
  6N force evaluations per cell for harmonic Gamma-point modes in THz.
  These four descriptors also save full per-structure JSON under `--save-plot`.
- `--exafs A-B` and `--harmonic-fit A-B` work from the geometry alone; FEFF
  options need a FEFF executable, which is not bundled. See
  [EXAFS descriptors and FEFF spectra](#exafs-descriptors-and-feff-spectra)
  below.
- `--smearing SIGMA` sets the Gaussian smearing of g(r) (default 0.05 Å; 0 for the
  raw histogram). `--cutoff` is `auto-rdf` (first minimum of each partial g(r),
  so every pair gets its own value), `auto` (radii table), a number in Å, or
  per-pair overrides such as `"In-O=2.6,Zn-O=2.3"` that keep `auto-rdf` for the
  other pairs. For elements bonded to several partner types (O in IGZO) the
  report adds the total coordination over all bonded partners.

`--save-plot DIR` writes RDF and coordination PNGs and CSVs, plus angle
outputs when valid triplets exist and density outputs for ensembles with
at least two structures. `--save-pdf` adds PDF copies. Optional flags add S(q),
ring and total-coordination plots and data; partial/pair-panel plots reuse
the corresponding total CSV. Connectivity and Voronoi outputs are CSV files.
See the [analysis output reference](https://smtg-bham.github.io/AmorphGen/guides/analysis.html#outputs-explained)
for filenames.

### Worked example: a multi-cation oxide (a-IGZO)

Four elements give ten element pairs, three different cation sizes and an
oxygen that is shared between them. One command covers it:

```bash
amorphgen --analyse --input-dir random_opt/ \
    --sq --sq-partials --pair-panels \
    --total-cn O --total-cn "O:In+Zn+Ga" \
    --save-report report.txt --save-plot plots/
```

What to read in the output:

- The header lists the cutoff in force for every pair. `auto-rdf` gives each
  pair its own value from the first minimum of its g(r) (Ga–O 2.03, Zn–O 2.25,
  In–O 2.47 Å here). One number for all pairs would count second-shell oxygens
  around the small Ga cation, so if you override, do it per pair:
  `--cutoff "In-O=2.6"` keeps `auto-rdf` for the rest.
- `Bonding coordination numbers` covers the cation–O pairs (Ga–O 3.9, In–O 5.1,
  Zn–O 3.9) and, because O has three partner types, a `Total coordination`
  block with `O-(Ga+In+Zn)`. Cation–cation and O–O contacts are listed apart as
  `Non-bonded contacts` and never enter the coordination or the angles.
- `--total-cn` adds any total you name: `O` counts all bonded partners,
  `O:In+Ga` only the two larger cations.
- `--sq-partials` prints the first peak of each Faber-Ziman partial S_ab(q)
  and writes them next to the total S(q). The partials do not depend on
  `--sq-weighting`; the weighting only combines them into the total.
- `--pair-panels` puts each pair in its own panel for g(r) and for S_ab(q),
  which is easier to read than ten curves on one axis.

Files this writes in `plots/`: `analysis_rdf` (all partials plus `g(r)_Total`
in the CSV), `analysis_rdf_panels.png`, `analysis_cn` (Ga–O, In–O, Zn–O and
the O total), `analysis_cn_total` (the requested totals), `analysis_sq` (total
S(q) with `s_<pair>` columns), `analysis_sq_partials.png`,
`analysis_sq_partials_panels.png`, `analysis_angles` and `analysis_density`.

The same analysis from Python:

```python
from amorphgen.analysis import StructureAnalyser

sa = StructureAnalyser("optimised_structures/")      # a directory or a list of files
print(sa.summary())
rdf  = sa.rdf(pair="Ge-O", sigma=0.05)              # r, g_r
sq   = sa.structure_factor_direct(weighting="neutron", sigma_q=0.05, partials=True)
rings = sa.ring_statistics()                         # ring_sizes, counts, fractions
conn  = sa.polyhedral_connectivity()                 # corner/edge/face sharing
sa.save_report("report.txt")
sa.plot(output_dir="plots/")
```

Measured S(q) or T(r) can be compared with pointwise ensemble bands and
goodness-of-fit metrics:

```python
from amorphgen.analysis import save_experiment_comparison, save_xrd_pattern

fit = sa.compare_experiment("measured_sq.dat", kind="sq", x_range=(1.5, 10),
                            calculation_options={"qmax": 12, "sigma_q": 0.05})
print(fit["metrics"])  # RMSE, MAE, bias, Rw; chi-square with measurement sigma
save_experiment_comparison(fit, output_dir="comparison/")
xrd = sa.xrd_pattern(wavelength=1.5406, qmax=8, nq=400)
save_xrd_pattern(xrd, output_dir="comparison/")
```

The CLI equivalents are `--experiment-sq FILE`, `--experiment-tr FILE` and
`--xrd`, with `--save-plot DIR` for exports. Experimental text/CSV files have
coordinate, value and optional one-sigma uncertainty columns. XRD returns
coherent intensity per atom versus 2θ before instrument corrections. The
analysis guide covers file formats, fit definitions, scattering conventions
and the reference-YAML format.

### EXAFS descriptors and FEFF spectra

EXAFS analysis of the ensemble has three levels, kept separate because they
answer different questions:

1. `--exafs Ga-O` gives the geometric first shell around each Ga: N, mean R,
   σ², the skewness cumulant C₃, C₄ and an effective distance, with bootstrap
   errors over structures. These describe the model; they are not fitted
   EXAFS values.
2. `--harmonic-fit Ga-O` fits a single Gaussian shell to the ensemble's own
   first shell, as a standard EXAFS fit would. In a skewed amorphous shell the
   fit returns a lower N, a shorter R and a smaller σ² than the geometry; the
   difference is the bias to expect when comparing with fitted experimental
   values.
3. FEFF spectra: `--feff-write DIR` writes one FEFF input per sampled absorber
   site, `--feff-run` runs them in parallel (`--feff-workers N`) and collects
   them, and `--feff-collect DIR` collects trees run elsewhere, for example as
   a Slurm array. χ(k) is averaged over sites within each structure, then over
   structures, before the Fourier transform. `--resume` skips finished jobs
   whose inputs are unchanged, and `--feff-card KEY=VALUE` sets any FEFF card,
   such as `--feff-card RPATH=8`.

`--save-plot DIR` writes `analysis_<El>_feff_chik` (k-weighted χ(k)) and
`analysis_<El>_feff_chir` (phase-uncorrected |χ(R)|) with 95% bootstrap bands
over structures, a CSV beside each figure, and a text report. The same steps
are available in Python:

```python
from amorphgen.analysis import StructureAnalyser
from amorphgen.analysis.feff import feff_pipeline

sa = StructureAnalyser("optimised_structures/")
shell = sa.exafs_descriptors("Ga-O")["Ga-O"]           # N, R, sigma2, C3, C4, R_eff
fit = sa.harmonic_fit("Ga-O", kmin=3, kmax=12)["Ga-O"]  # N_fit, R_fit, sigma2_fit, biases

runs = feff_pipeline(sa.atoms_list, "Ga", "feff", executable="/path/to/feff8l",
                     workers=8, n_sites=5, kmin=3, kmax=12, plot_dir="exafs")
print(runs["Ga"]["report"])
```

Set `kmin`/`kmax` (and `--harmonic-kmin`/`--harmonic-kmax` on the command
line) to the range of the experiment you compare with; the fit bias grows
with `kmax`.

The number of sites and structures should be chosen by a convergence test,
which [Tutorial 9](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T9_exafs/tutorial_9_exafs.ipynb)
walks through. The [EXAFS guide](https://smtg-bham.github.io/AmorphGen/guides/exafs.html)
covers the FEFF settings, potential composition for periodic cells, FEFF's
path limit and how to compare with measured spectra.

</details>

---

<details>
<summary><h2>Generating multiple independent structures (batch quench)</h2></summary>

### Step 1: Run stages 1–4 and save the high-temperature trajectory

```bash
amorphgen POSCAR \
    --stages 1 2 3 4 \
    --eq-high-steps 100000 \
    --work-dir melt_run/
```

### Step 2: Batch quench N runs from snapshots

`--snapshot-dir` accepts a directory of structures or a trajectory file. The
command below extracts 20 evenly spaced frames from the saved trajectory. Use
`--burn-in-frames` to exclude an initial unequilibrated portion; choose snapshot
spacing long enough for the structural correlations relevant to your system.
For adaptive burn-in and spacing, replace `--select uniform` with
`--select decorrelated`; this may select fewer than 20 frames and reports the
estimated effective independent snapshot count.

```bash
amorphgen --batch-quench \
    --snapshot-dir melt_run/stage4_eq_traj.xyz \
    --n-runs 20 --select uniform \
    --batch-stages 5 6 7 \
    --work-dir batch_run/
```

```python
from amorphgen import extract_snapshots
from amorphgen.pipeline import batch_quench

snapshot_paths = extract_snapshots(
    "melt_run/stage4_eq_traj.xyz", n_snapshots=20, output_dir="snapshots",
)
results = batch_quench.run(
    snapshot_files=snapshot_paths,
    n_runs=20,
    select="uniform",
    work_dir="batch_run",
)
```

Each run gets its own subdirectory: `batch_run/run_0000/`, `batch_run/run_0001/`, …

### Resuming an interrupted batch

If a batch job times out, resubmit with `--resume`; already-completed runs are skipped:

```bash
amorphgen --batch-quench \
    --snapshot-dir melt_run/stage4_eq_traj.xyz \
    --n-runs 20 --select uniform \
    --resume \
    --work-dir batch_run/
```

### Hybrid workflow: random generation → high-T equilibration → batch quench

An alternative approach combines random structure generation with
high-temperature equilibration to skip the slow heating stage:

```
Random structure (target density)
    │
    ▼
Optimise (positions only - preserves density)
    │
    ▼
Equilibrate at T_melt (NVT, 20+ ps)
    │
    ├── snapshot 0 ──→ Quench → Low-T eq → Opt → amorphous_0
    ├── snapshot 1 ──→ Quench → Low-T eq → Opt → amorphous_1
    └── ...
```

```python
from amorphgen.pipeline.random_gen import generate_random
from amorphgen.pipeline.opt_cell import run as opt_run
from amorphgen.pipeline.equilibrate import run as eq_run
from amorphgen import extract_snapshots
from amorphgen.pipeline import batch_quench
from amorphgen.utils import get_calculator

# Step 1: Generate random structure (auto minsep from Shannon radii)
atoms = generate_random(
    composition={"Ti": 8, "O": 16},
    target_density=3.2,       # optional, auto-estimated if omitted
    target_cn={"Ti": 6},      # optional, enables coordination-aware placement + CN-aware radii
)

# Step 2: Optimise (positions only)
calc = get_calculator(model="chgnet", device="cpu")
optimised = opt_run(
    atoms, cfg_override={"opt": {"fmax": 0.1, "cell_filter": "none"}},
    calc=calc, work_dir="hybrid_seed",
)

# Step 3: Equilibrate at 2000 K
liquid = eq_run(optimised, cfg_override={
    "eq_high": {"ensemble": "NVT", "T": 2000, "steps": 40000, "timestep": 0.5},
}, calc=calc, stage="high", work_dir="hybrid_liquid")

# Step 4: Extract snapshots and batch quench (Stages 5 → 6 → 7)
snapshot_files = extract_snapshots(
    "hybrid_liquid/stage4_eq_traj.xyz", n_snapshots=5,
    output_dir="hybrid_snapshots", burn_in_frames=100,
)
batch_quench.run(
    snapshot_files, work_dir="hybrid_quenches", calc=calc,
    cfg_override={"quench": {"T_start": 2000}},
)
```

See [Tutorial 5](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T5_mix_random_MQ/tutorial_5_batch_quench.ipynb)
for a complete working example.

</details>

---

<details>
<summary><h2>Ensemble choice</h2></summary>

| Stage | Default | Override flag |
|-------|---------|--------------|
| Stage 2 pre-melt eq | NVT | `--eq-premelt-ensemble NPT` |
| Stage 3 melt | NPT | `--melt-ensemble NVT` |
| Stage 4 high-T eq | NPT (MTK) | `--eq-high-ensemble NVT` |
| Stage 5 quench | NVT | `--quench-ensemble NPT` |
| Stage 6 low-T eq | NVT | `--eq-low-ensemble NPT` |

</details>

---

<details>
<summary><h2>Heating / cooling rate</h2></summary>

```bash
# At a 0.5 fs timestep: 100 K/ps heating and 25 K/ps cooling
amorphgen POSCAR --timestep 0.5 \
    --melt-T-step 100 --melt-steps-per-T 2000 \
    --quench-T-step -50 --quench-steps-per-T 4000
```

For `--quench-T-step -100` and `--timestep 0.5`, common cooling rates are:

| Rate | `--quench-steps-per-T` | Time (3000 → 300 K) |
|------|------------------------|----------------------|
| 200 K/ps | 1000 | 13.5 ps |
| 100 K/ps (default) | 2000 | 27 ps |
| 10 K/ps | 20000 | 270 ps |
| 1 K/ps | 200000 | 2700 ps |

</details>

---

<details>
<summary><h2>Trajectory format</h2></summary>

| Format | Extension | Notes |
|--------|-----------|-------|
| `extxyz` | `.xyz` | **Default.** ASE extended XYZ (cell + energy + forces). Readable by OVITO, VESTA, ASE. |
| `xyz` | `.xyz` | Plain XYZ (positions only) |
| `traj` | `.traj` | ASE binary |
| `lammps-dump` | `.dump` | LAMMPS text dump |

</details>

---

<details>
<summary><h2>Available models</h2></summary>

| Name | Backend | Notes |
|------|---------|-------|
| `mace-mpa-0` | MACE | default (MPTrj + sAlex) |
| `mace-omat-0-medium` | MACE | OMAT, excellent phonons (ASL license) |
| `mace-matpes-r2scan` | MACE | MATPES, r²SCAN functional (ASL license) |
| `turbomace` | TurboMACE | Exported MACE checkpoint via `--model-path potential.tmace` |
| `chgnet` | CHGNet | Charge-informed, good CPU speed |
| `7net-mf-ompa` | SevenNet | Multi-fidelity foundation, OMat+MPtrj+Alexandria |
| `lennard-jones` | Classical | Pair potential, no GPU needed |
| `buckingham` | Classical | Buckingham + Coulomb (Ewald summation by default, Wolf optional), no GPU needed |
| `ace` | ACE | Potential file via `--model-path pot.yace` (pyace, CPU) |
| `lammps` | LAMMPS | Any pair style via `--pair-style` / `--pair-coeff` (LAMMPSlib, CPU) |

```bash
amorphgen --list-models   # full table of all models grouped by backend
```

</details>

---

<details>
<summary><h2>Full configuration reference</h2></summary>

Use [example_config.yaml](https://github.com/SMTG-Bham/AmorphGen/blob/main/amorphgen/configs/example_config.yaml) for the annotated
YAML reference and [the configuration guide](https://github.com/SMTG-Bham/AmorphGen/blob/main/docs/guides/yaml-config.md) for
precedence and stage options. Shared pipeline defaults live in
[default_config.py](https://github.com/SMTG-Bham/AmorphGen/blob/main/amorphgen/configs/default_config.py); individual stage
functions supply additional defaults. `amorphgen --help` lists CLI options.

Python callers can pass the same configuration mapping as `cfg_override`:

```python
from amorphgen import MeltQuenchPipeline

pipe = MeltQuenchPipeline(
    input_file="POSCAR",
    work_dir="my_run",
    cfg_override={
        "model": "mace-mpa-0",
        "device": "auto",
        "opt": {"fmax": 0.02},
        "quench": {"rate": 10},  # K/ps; overrides steps_per_T
    },
)
```

</details>

---

<details>
<summary><h2>Output files</h2></summary>

| Stage | Trajectory | Final structure | Log |
|-------|-----------|-----------------|-----|
| 1 | `stage1_opt.traj` | `stage1_opt.cif` + `stage1_opt.xyz` | `stage1_opt.log` |
| 2 | `stage2_eq_traj.xyz` | `stage2_eq.xyz` | `stage2_eq.log` |
| 3 | `stage3_melt_traj.xyz` | `stage3_melted.xyz` | `stage3_melt.log` |
| 4 | `stage4_eq_traj.xyz` | `stage4_eq.xyz` | `stage4_eq.log` |
| 5 | `stage5_quench_traj.xyz` | `stage5_quenched.xyz` | `stage5_quench.log` |
| 6 | `stage6_eq_traj.xyz` | `stage6_eq.xyz` | `stage6_eq.log` |
| **7** | `stage7_opt.traj` | **`stage7_opt.cif`** + `stage7_opt.xyz` | `stage7_opt.log` |

</details>

---

<details>
<summary><h2>Tutorials</h2></summary>

**Start here**:

| Tutorial | Description |
|----------|-------------|
| [Tutorial 1](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T1_5min_intro/tutorial_1_5min_intro.ipynb) | Quick-start tutorial: orientation: what it does, the three workflows, decision tree, one live demo (random + CHGNet relax on a-SiO₂) |

Workflow tutorials (each reports the wall time measured on the CPU it was validated on):

| Tutorial | Description |
|----------|-------------|
| [Tutorial 2](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T2_automated_random_gen/tutorial_2_automated_random_gen.ipynb) | Zero-config random gen: composition is the only input; auto-derive minsep, density, target CN, oxidation state across 8 material classes (Si, SiO₂, In₂O₃, CdTe, AlN, LiCl, TiO₂, Cu). Each structure is CHGNet-relaxed and saved to `output_T2/` |
| [Tutorial 3](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T3_random_gen/tutorial_3_random_generation.ipynb) | Explicit control + ensemble analysis: the opposite end of T2: hand-picked minsep (from crystalline bond lengths) and target density (from cited amorphous-thin-film references), 5-structure ensembles per system, quantitative RDF / energy / CN / bond-angle analysis vs the crystalline reference (In₂O₃, TiO₂, Al₂O₃, Ga₂O₃; MACE-MPA-0) |
| [Tutorial 4](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T4_MQ_via_7_steps/tutorial_4_melt_quench.ipynb) | Full 7-stage melt-quench from crystalline SiO₂ (CHGNet on CPU; flip the backend toggle for MACE on GPU) |
| [Tutorial 5](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T5_mix_random_MQ/tutorial_5_batch_quench.ipynb) | Hybrid workflow: random gen → high-T equilibration → batch quench (TiO₂) |
| [Tutorial 6](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T6_classical_potential/tutorial_6_classical_potential.ipynb) | Classical potential (Buckingham+Coulomb) relaxation, no GPU needed (SiO₂, Al₂O₃, TiO₂) |
| [Tutorial 8](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T8_validation_workflow/tutorial_8_validation_workflow.ipynb) | Analysis through the Python API: partial RDFs, CN and angles with ensemble intervals, O–O dimers, polyhedral connectivity, rings, X-ray and neutron S(q), T(r)/G(r), and a relaxed-vs-annealed comparison, on ten relaxed and ten annealed 400-atom a-Ga₂O₃ cells from the software paper (shipped); each step with its `--analyse` line. No MLIP needed; ~1 min |
| [Tutorial 9](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T9_exafs/tutorial_9_exafs.ipynb) | EXAFS on the Tutorial 8 a-Ga₂O₃ cells: Ga–O first-shell cumulants and their skew, the bias of a Gaussian EXAFS fit, FEFF inputs for sampled Ga sites, then `feff_pipeline()` from structures to ensemble-averaged χ(k) and \|χ(R)\| with bootstrap bands, and a FEFF path-length convergence check; each step with its `--analyse` line. Sections 1–3 need no FEFF (seconds); sections 4–5 need an external FEFF8.5L (~1.5 min with 4 workers) |

Application case studies (these assume you have done the workflow tutorials):

| Tutorial | Description |
|----------|-------------|
| [Tutorial 7](https://github.com/SMTG-Bham/AmorphGen/blob/main/Tutorials/T7_application_dimer_dissociation/tutorial_7_dimer_dissociation.ipynb) | Defect chemistry: O–O peroxide dimer dissociation kinetics in amorphous In₂O₃, with Arrhenius temperature scan |

</details>

---

<details>
<summary><h2>Package layout</h2></summary>

```
AmorphGen/
├── .github/workflows/
│   └── test.yml                    ← CI (Linux/macOS, backends, min deps, wheel)
├── amorphgen/
│   ├── __init__.py                 ← public API and package version
│   ├── cli.py                      ← CLI entry point (amorphgen command)
│   ├── configs/
│   │   ├── default_config.py       ← all default parameters
│   │   ├── yaml_config.py          ← YAML config loader
│   │   └── example_config.yaml     ← example YAML with all options
│   ├── analysis/                  ← StructureAnalyser, RDF, CN, S(q), EXAFS/FEFF, validation
│   ├── pipeline/
│   │   ├── run_pipeline.py         ← MeltQuenchPipeline orchestrator
│   │   ├── opt_cell.py             ← Stages 1 & 7 (optimisation) + batch_optimize()
│   │   ├── equilibrate.py          ← Stages 2, 4, 6 (constant-T equilibration)
│   │   ├── melt_cell.py            ← Stage 3 (heat ramp)
│   │   ├── quench.py               ← Stage 5 (cool ramp)
│   │   ├── batch_quench.py         ← batch runner: Stages 5 → 6 → 7 on N snapshots
│   │   └── random_gen.py           ← random + coordination-aware placement
│   └── utils/
│       ├── calculators.py          ← multi-backend calculator factory
│       ├── radii.py                ← Shannon/metallic radii, minsep, density estimation
│       └── common.py               ← dynamics builder, logger, trajectory writer
├── build_tools/                    ← conda environment files (user + dev)
├── test/                           ← unit and optional backend integration tests
├── pyproject.toml
├── LICENSE                         ← MIT
└── README.md
```

</details>

---

<details>
<summary><h2>HPC (Slurm) workflows</h2></summary>

Generate portable job scripts, arrays and dependency chains from one YAML file:

```bash
amorphgen-slurm examples/slurm_workflow.yaml --output-dir jobs
bash jobs/submit.sh --account=your-project
```

Edit [the example workflow](https://github.com/SMTG-Bham/AmorphGen/blob/main/examples/slurm_workflow.yaml) for your paths and
resources. The generator writes standalone `.slurm` scripts and a submission
script; it does not submit jobs. The default profile is generic; add
`--profile bluebear` for BlueBEAR defaults. Arrays give every task its own
work directory, and `aftercorr` dependencies connect matching array tasks.

Generated scripts handle `USR1` and `TERM` so resumable AmorphGen commands can
stop at a checkpoint boundary. Include `--resume` in those commands. Optional
requeue restarts interrupted jobs when the cluster permits it; preemption
signals and grace periods are configured by the site. Completed structures
are reused, unfinished optimisations restart, and MD resumes from saved
frames without promising bitwise continuation.

The `examples/*.slurm` scripts (the generic examples and the software-paper
runs) also support signal handling and dependency submission. Set `AMORPHGEN_VENV`, choose your account with
`sbatch --account=your-project`, and create `logs/` before submitting.
See the [HPC guide](https://smtg-bham.github.io/AmorphGen/guides/hpc.html) for the YAML format, array isolation,
dependency conditions and restart limits.

</details>

---

<details>
<summary><h2>Dependencies</h2></summary>

| Package | Purpose |
|---------|---------|
| `ase` | MD engine, optimisers, I/O |
| `numpy` | Array operations |
| `scipy` | Vectorized erfc for Coulomb (classical) |
| `pyyaml` | YAML configuration |
| `matplotlib` | Analysis plots |
| `torch` | Tensor runtime installed by optional MLIP / torch-sim dependencies |
| `mace-torch` | MACE calculator (optional) |
| `turbomace` | Energy, forces and stress from exported MACE models (optional) |
| `chgnet` | CHGNet calculator (optional) |
| `sevenn` | SevenNet calculator (optional) |
| `torch-sim-atomistic` | Batched GPU engine for ensembles, `--engine torchsim` (optional, Python 3.12+) |
| `python-ace` | ACE potential files via pyace (optional) |
| `lammps` | LAMMPS pair styles via ASE's LAMMPSlib (optional) |
| FEFF8.5L / FEFF10 | EXAFS spectra for `--feff-run` (optional external executable, not bundled) |

</details>

---

<details>
<summary><h2>Citation</h2></summary>

If you use AmorphGen in your research, please cite the paper
(arXiv:2611.29539), the software version you used, and the potential(s) you used.

**AmorphGen:**
```bibtex
@article{kaewmeechai2026amorphgen,
  author  = {Kaewmeechai, Chaiyawat and Slocombe, Louie and Manche, Alexis G. and Scanlon, David O.},
  title   = {AmorphGen: A Python package for amorphous structure generation
             with machine-learning and classical interatomic potentials},
  journal = {arXiv preprint arXiv:2611.29539},
  year    = {2026},
  doi     = {10.48550/arXiv.2611.29539}
}

@misc{amorphgen,
  author = {Kaewmeechai, Chaiyawat and Slocombe, Louie and Manche, Alexis G. and Scanlon, David O.},
  title  = {AmorphGen: A Python package for amorphous structure generation
            with machine-learning and classical interatomic potentials},
  year   = {2026},
  doi    = {10.5281/zenodo.24207926},
  url    = {https://github.com/SMTG-Bham/AmorphGen}
}
```

**Foundation potentials (cite the one you used):**

**MACE-MP:**
```bibtex
@article{batatia2023foundation,
  title   = {A foundation model for atomistic materials chemistry},
  author  = {Ilyes Batatia and others},
  year    = {2023},
  eprint  = {2401.00096},
  archivePrefix = {arXiv},
}
```

**CHGNet:**
```bibtex
@article{deng2023chgnet,
  title   = {CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling},
  author  = {Bowen Deng and others},
  journal = {Nature Machine Intelligence},
  year    = {2023},
}
```

**SevenNet:**
```bibtex
@article{park2024sevennet,
  title   = {Scalable parallel algorithm for graph neural network interatomic potentials in molecular dynamics simulations},
  author  = {Park, Yutack and Kim, Jaesun and Hwang, Seungwoo and Han, Seungwu},
  journal = {Journal of Chemical Theory and Computation},
  year    = {2024},
}
```

**ACE potentials** (cite the potential's own paper as well):
```bibtex
@article{drautz2019ace,
  title   = {Atomic cluster expansion for accurate and transferable interatomic potentials},
  author  = {Drautz, Ralf},
  journal = {Physical Review B},
  volume  = {99},
  pages   = {014104},
  year    = {2019},
}
@article{lysogorskiy2021pace,
  title   = {Performant implementation of the atomic cluster expansion (PACE) and application to copper and silicon},
  author  = {Lysogorskiy, Yury and others},
  journal = {npj Computational Materials},
  volume  = {7},
  pages   = {97},
  year    = {2021},
}
@article{bochkarev2022pacemaker,
  title   = {Efficient parametrization of the atomic cluster expansion},
  author  = {Bochkarev, Anton and others},
  journal = {Physical Review Materials},
  volume  = {6},
  pages   = {013804},
  year    = {2022},
}
```

**LAMMPS** (cite the pair style's own paper as well):
```bibtex
@article{thompson2022lammps,
  title   = {LAMMPS - a flexible simulation tool for particle-based materials modeling at the atomic, meso, and continuum scales},
  author  = {Thompson, Aidan P. and others},
  journal = {Computer Physics Communications},
  volume  = {271},
  pages   = {108171},
  year    = {2022},
}
```

</details>

---

<details>
<summary><h2>License</h2></summary>

MIT

</details>

<details>
<summary><h2>Development notes</h2></summary>

Parts of this codebase were developed with assistance from an AI tool,
Anthropic's Claude, for code drafting, refactoring, and
documentation. All AI-assisted code was reviewed, tested, and validated
by the authors, who take full responsibility for the contents of this
repository.

</details>
