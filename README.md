# DriveMind

**A research framework for vision-based autonomous driving with Deep Reinforcement Learning.**

![Status](https://img.shields.io/badge/status-pre--implementation-orange)
![Python](https://img.shields.io/badge/python-3.10-blue)
![Simulator](https://img.shields.io/badge/simulator-MetaDrive%200.4.3-informational)
![License](https://img.shields.io/badge/license-not%20yet%20specified-lightgrey)

DriveMind is a research-oriented framework for implementing, training, evaluating, and
comparing Deep Reinforcement Learning (DRL) algorithms on vision-based autonomous driving
tasks in the [MetaDrive](https://github.com/metadriverse/metadrive) simulator.

The framework is designed around **end-to-end visual learning**: the driving policy receives
RGB camera observations and emits continuous vehicle control commands. Privileged simulator
state — such as ego position, surrounding vehicle coordinates, or ground-truth dynamics — is
deliberately excluded from the default observation pipeline so that reported performance
reflects what can be learned from pixels alone.

The algorithms under investigation are:

- **PPO** — Proximal Policy Optimization (on-policy, stochastic policy)
- **SAC** — Soft Actor-Critic (off-policy, maximum-entropy)
- **TD3** — Twin Delayed Deep Deterministic Policy Gradient (off-policy, deterministic policy)

The central research question is:

> How do PPO, SAC, and TD3 perform on vision-based autonomous driving, and how well do the
> resulting policies generalize to previously unseen maps, scenarios, and traffic conditions?

> **Project stage:** DriveMind is at an early stage. The repository currently contains a
> directory skeleton, a MetaDrive installation, and a simulator smoke-test script. No DRL
> algorithm, CNN extractor, environment wrapper, or training pipeline has been implemented
> yet. See [Current Project Status](#9-current-project-status) for a verified inventory.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Objectives](#2-research-objectives)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Project Structure](#5-project-structure)
6. [Implementation Roadmap](#6-implementation-roadmap)
7. [Experimental Design](#7-experimental-design)
8. [Experimental Design Principles](#8-experimental-design-principles)
9. [Current Project Status](#9-current-project-status)
10. [Installation and Usage](#10-installation-and-usage)
11. [Development Guidelines](#11-development-guidelines)
12. [Reproducibility](#12-reproducibility)
13. [Contributing and Reporting](#13-contributing-and-reporting)
14. [License](#14-license)
15. [Acknowledgements](#15-acknowledgements)

---

## 1. Project Overview

MetaDrive provides procedurally generated multi-agent driving scenarios with configurable
observation and action spaces. DriveMind builds on MetaDrive to create a controlled
experimental testbed for comparing DRL algorithms under a **shared visual observation
pipeline** and a **shared continuous control interface**.

The design goals are:

| Goal | Description |
| --- | --- |
| **Visual end-to-end learning** | Policies learn from RGB camera frames, not from hand-engineered or privileged state vectors. |
| **Algorithmic comparability** | PPO, SAC, and TD3 are trained and evaluated under identical environment, observation, reward, and action settings. |
| **Generalization focus** | Training maps and evaluation maps are strictly separated; transfer to unseen maps is treated as a first-class result rather than an afterthought. |
| **Reproducibility** | Seeds, configurations, checkpoints, and evaluation protocols are recorded and versioned. |
| **Modularity** | Simulator integration, observation handling, feature extraction, algorithms, training, and evaluation are independent components. |

Each algorithm is expected to be usable with either a default or algorithm-specific
configuration, while sharing the same environment wrapper and CNN feature extractor so that
differences in results can be attributed to the learning algorithm rather than to
inconsistent experimental conditions.

---

## 2. Research Objectives

1. **Integrate MetaDrive** as the autonomous driving simulator and establish a stable,
   scriptable interface to its environments.
2. **Implement RGB camera-based visual observations**, replacing or wrapping MetaDrive's
   default low-dimensional state observations.
3. **Develop CNN-based visual feature extractors** capable of producing compact feature
   representations from camera frames.
4. **Implement multiple DRL algorithms** — PPO, SAC, and TD3 — with continuous action
   support and visual observation inputs.
5. **Train agents using visual observations only**, ensuring that no privileged simulator
   state leaks into the default policy input.
6. **Compare algorithm performance** under consistent experimental conditions: identical
   observation pipeline, reward specification, action space, evaluation maps, and seeds.
7. **Investigate generalization** across unseen maps and driving scenarios, including
   procedurally generated environments not present during training or model selection.
8. **Evaluate robustness** under different traffic conditions, such as varying traffic
   density and agent behavior.
9. **Ensure reproducibility** through controlled random seeds, saved configurations, and
   documented evaluation protocols.

### Scope and Non-Goals

- DriveMind is a research testbed, not a production autonomous driving stack.
- Simulator results are not claims about real-world driving safety or performance.
- Multi-agent learning, imitation learning, and sim-to-real transfer are outside the current
  scope, though the architecture should not preclude them.

---

## 3. System Architecture

### 3.1 High-Level Pipeline

```mermaid
flowchart TD
    A["MetaDrive Simulator<br/>(procedural maps, traffic, dynamics)"] --> B["Vehicle RGB Camera<br/>(onboard sensor)"]
    B --> C["Image Preprocessing<br/>(resize, normalize, stack)"]
    C --> D["CNN Feature Extractor<br/>(PyTorch)"]
    D --> E{"DRL Algorithm"}
    E --> F["PPO"]
    E --> G["SAC"]
    E --> H["TD3"]
    F --> I["Continuous Vehicle Control<br/>(steering, throttle/brake)"]
    G --> I
    H --> I
    I --> A
```

### 3.2 Component Responsibilities

| Component | Responsibility |
| --- | --- |
| **MetaDrive Simulator** | Generates maps and scenarios, simulates vehicle dynamics and traffic agents, computes rewards and termination signals, and exposes a Gymnasium-style `reset` / `step` interface. |
| **Vehicle RGB Camera** | Produces the primary observation: a first-person (or configurable) camera image rendered by the simulator. This is the only default policy input. |
| **Image Preprocessing** | Converts raw frames into a fixed tensor format: resizing, color-space handling, scaling/normalization, channel ordering, and optional frame stacking. Must be deterministic and identical across algorithms. |
| **CNN Feature Extractor** | Encodes image tensors into compact feature vectors. Shared across algorithms by default so that comparisons are fair; architecture and output dimension are configuration-driven. |
| **DRL Algorithms** | Learn a policy mapping visual features to continuous actions. PPO uses an on-policy actor-critic objective; SAC uses off-policy maximum-entropy learning; TD3 uses deterministic double-critic learning with delayed policy updates and target smoothing. |
| **Continuous Vehicle Control** | Maps policy outputs to MetaDrive's continuous action space (steering and throttle/brake), with clipping and, where required, action scaling. |
| **MetaDrive Environment** | Receives actions each step and advances the simulation, returning the next observation, reward, and termination/truncation flags. |

### 3.3 End-to-End Visual Learning Contract

DriveMind is designed around **visual end-to-end learning**. The default observation is an
image (optionally a stack of recent images). The following inputs are **not** part of the
default policy input:

- ego vehicle position, heading, velocity, or acceleration;
- coordinates, velocities, or metadata of surrounding vehicles;
- lane geometry, route waypoints, or navigation vectors;
- simulator ground-truth state of any kind;
- reward components or diagnostic values.

Any experiment that adds such inputs — for example, a navigation or route hint, a
low-dimensional auxiliary vector, or a hybrid image-plus-state observation — must be
documented explicitly as a **separate experiment** with its own configuration, clearly
labelled as non-visual or hybrid, and reported separately from the visual baselines. It must
not be silently mixed into the main results.

### 3.4 Design Rationale

- **Single shared pipeline.** Holding the simulator, observation, and action configuration
  constant isolates algorithmic differences.
- **Explicit interface boundaries.** The simulator, wrapper, extractor, and algorithm live in
  separate modules so that each can be tested and replaced independently.
- **Configuration over code.** Map sets, camera resolution, seeds, and hyperparameters belong
  in configuration files, not hard-coded in training scripts.
- **Generalization by construction.** Evaluation environments are selected and frozen before
  training begins, and are excluded from training and model selection.

---

## 4. Technology Stack

The table distinguishes what is **verified as installed in the current environment** from
what is **planned**. Planned dependencies are not yet installed; see
[Current Project Status](#9-current-project-status).

| Technology | Role | Status |
| --- | --- | --- |
| **Python 3.10** | Runtime and language baseline. | Installed (`3.10.22` in `.venv`) |
| **MetaDrive Simulator** | Driving simulation, maps, scenarios, cameras, rewards. | Installed (`metadrive-simulator 0.4.3`, editable local clone) |
| **Panda3D** | Rendering engine used internally by MetaDrive. | Installed (`1.10.16`, transitive dependency) |
| **Gymnasium** | Environment API standard (`reset` / `step`, spaces). | Installed (`1.4.0`) |
| **NumPy** | Array and numeric operations. | Installed (`2.2.6`) |
| **OpenCV** | Image preprocessing and visualization. | Installed (`opencv-python 5.1.0.95`) |
| **PyTorch** | Neural networks, CNN extractor, DRL training. | **Planned — not installed** |
| **Stable-Baselines3** | Reference implementations of PPO, SAC, TD3 and policy integration. | **Planned — not installed** |
| **TensorBoard** | Training metric logging and visualization. | **Planned — not installed** |
| **uv** | Python version and virtual environment management. | Installed (`0.13.9`) |

**Note on versions.** The versions above reflect the environment inspected while writing this
document. They are not a locked dependency specification. A lockfile and a formal dependency
manifest do not exist in the repository yet (see
[Project Structure](#5-project-structure)); reproducing results across machines will require
one.

**Note on hardware.** PyTorch is planned but not installed, so GPU availability has not been
verified for this project. CNN training on camera observations is substantially more
expensive than training on low-dimensional state, and the experimental protocol should record
the hardware used for every run.

---

## 5. Project Structure

The following structure is **proposed**. Directories marked "(created, empty)" currently
exist but contain no source files; files that do not exist are marked accordingly.

```text
DriveMind/
│
├── configs/                    # (created, empty) experiment and algorithm configuration
│   ├── environment/
│   ├── algorithms/
│   └── experiments/
│
├── environments/               # (created, empty) simulator integration and wrappers
│   ├── metadrive_env.py
│   └── observation_wrapper.py
│
├── models/                     # (created, empty) network definitions — see caveat below
│   ├── cnn_extractor.py
│   └── feature_extractors.py
│
├── algorithms/                 # (planned) algorithm-specific components
│   ├── ppo/
│   ├── sac/
│   └── td3/
│
├── training/                   # (created, empty) training loop and utilities
│   ├── train.py
│   ├── callbacks.py
│   └── checkpoint_manager.py
│
├── evaluation/                 # (created, empty) evaluation and metrics
│   ├── evaluate.py
│   ├── metrics.py
│   └── generalization.py
│
├── experiments/                # (created, empty) experiment definitions by map regime
│   ├── single_map/
│   ├── multi_map/
│   └── unseen_maps/
│
├── results/                    # (created, empty, Git-ignored) generated outputs
│
├── scripts/                    # (planned) helper and reproduction scripts
│
├── tests/                      # (planned) automated tests
│
├── metadrive/                  # (present) external dependency, editable clone, Git-ignored
├── .venv/                      # (present) Python 3.10 virtual environment, Git-ignored
├── .gitignore                  # (present)
├── test_environment.py         # (present) MetaDrive smoke test
└── README.md                   # (this file)
```

### Verified deviations from the proposed structure

The following points were observed in the repository and are recorded here so the documented
structure does not overstate what exists:

1. `algorithms/`, `scripts/`, and `tests/` **do not exist yet**.
2. All existing project directories (`configs/`, `environments/`, `evaluation/`,
   `experiments/`, `models/`, `results/`, `training/`) are **empty**.
3. `models/` is currently listed in `.gitignore`, together with `results/`, `checkpoints/`,
   and model artifact patterns (`*.pth`, `*.pt`, `*.zip`). As configured, source files placed
   in `models/` would **not be tracked by Git**. This must be resolved before `models/`
   holds source code — for example by tracking `models/*.py` while continuing to ignore
   `*.pth`, `*.pt`, and `*.zip`. The ignore file has intentionally not been changed.
4. `requirements.txt`, `pyproject.toml`, and `uv.lock` do **not** exist.
5. The repository has **no commits yet**; `.gitignore` and `test_environment.py` are
   untracked on branch `master`.
6. A root-level `test_environment.py` exists and is not part of the proposed tree above. It
   is a simulator smoke test, not a permanent test-suite entry; the `tests/` package is
   planned separately.

---

## 6. Implementation Roadmap

The project proceeds in phases. Each phase has explicit completion criteria, and later phases
assume earlier phases are complete. The status column reflects the verified state of the
repository at the time of writing; the phases themselves are the intended plan.

| Phase | Focus | Status |
| --- | --- | --- |
| **0** | Development environment | In Progress (partial) |
| **1** | MetaDrive exploration | In Progress (partial) |
| **2** | Computer vision integration | Not Started |
| **3** | Environment integration | Not Started |
| **4** | Visual feature extraction | Not Started |
| **5** | DRL algorithm implementation | Not Started |
| **6** | Baseline training | Not Started |
| **7** | Generalization experiments | Not Started |
| **8** | Evaluation and benchmarking | Not Started |
| **9** | Research analysis | Not Started |

### Phase 0 — Development Environment

- Set up Python 3.10.
- Create an isolated virtual environment.
- Install MetaDrive.
- Download MetaDrive assets.
- Install and verify the required dependencies.
- Verify PyTorch installation.

**Completion criteria:** the development environment is functional and MetaDrive can be
imported.

### Phase 1 — MetaDrive Exploration

- Run a basic MetaDrive environment.
- Understand the `reset` and `step` interfaces.
- Inspect observation spaces.
- Inspect action spaces.
- Understand episode termination.
- Understand reward signals.
- Explore map generation and scenario configuration.

**Completion criteria:** a working simulator test with documented observations and actions.

### Phase 2 — Computer Vision Integration

- Enable RGB camera observations.
- Extract camera frames.
- Visualize camera output.
- Verify image dimensions and data types.
- Implement image preprocessing.
- Evaluate image resolution choices.
- Investigate frame stacking if required.

**Completion criteria:** the environment consistently provides valid RGB observations.

### Phase 3 — Environment Integration

- Create a Gymnasium-compatible environment wrapper.
- Define observation spaces.
- Define continuous action spaces.
- Implement reward handling.
- Implement termination conditions.
- Validate the wrapper using Gymnasium tools.

**Completion criteria:** the environment passes the applicable Gymnasium environment checks.

### Phase 4 — Visual Feature Extraction

- Implement CNN feature extractors in PyTorch.
- Integrate CNN extractors with Stable-Baselines3 policies.
- Verify tensor dimensions and data flow.
- Test gradient propagation.
- Ensure compatibility with image observations.

**Completion criteria:** visual observations can pass through the CNN and produce valid
feature representations.

### Phase 5 — DRL Algorithm Implementation

Implement and configure PPO, SAC, and TD3. Each algorithm must support the selected visual
observation pipeline and continuous action space. Implementations must be modular and allow
algorithm-specific configurations.

**Completion criteria:** all three algorithms can initialize, interact with the environment,
and perform short training runs.

### Phase 6 — Baseline Training

- Establish baseline configurations.
- Train each algorithm.
- Record training metrics.
- Save checkpoints.
- Monitor experiments using TensorBoard.
- Evaluate basic driving performance.

**Completion criteria:** reproducible baseline results for each algorithm.

### Phase 7 — Generalization Experiments

Design controlled experiments:

| Experiment | Training setup | Evaluation setup |
| --- | --- | --- |
| **A — Single-map** | Train on a single fixed map. | Evaluate on unseen maps. |
| **B — Multi-map** | Train on multiple procedurally generated maps. | Evaluate on unseen maps. |

Test maps must be excluded from training and from model selection.

**Completion criteria:** comparable results across training and unseen environments.

### Phase 8 — Evaluation and Benchmarking

Evaluate success rate, collision rate, out-of-road rate, average episode reward, episode
length, training time, inference performance, and generalization gap. Use multiple random
seeds and report mean and standard deviation.

**Completion criteria:** a reproducible benchmarking report.

### Phase 9 — Research Analysis

- Compare PPO, SAC, and TD3.
- Compare single-map and multi-map training.
- Analyze generalization performance.
- Analyze failure cases.
- Investigate the effect of visual input resolution.
- Produce charts and research conclusions.

**Completion criteria:** a complete experimental report suitable for academic presentation
and further research.

---

## 7. Experimental Design

### 7.1 Experimental Pipeline

```mermaid
flowchart LR
    S["Seeded run<br/>(seed, config)"] --> T["Training<br/>(train maps only)"]
    T --> C["Checkpoints<br/>+ TensorBoard logs"]
    C --> M["Model selection<br/>(validation maps only)"]
    M --> E["Evaluation<br/>(held-out unseen maps)"]
    E --> R["Metrics aggregation<br/>(mean ± std over seeds)"]
    R --> A["Analysis<br/>(tables, charts, failure cases)"]
```

### 7.2 Controlled Variables

To attribute differences to the learning algorithm rather than to the environment, the
following are held constant across PPO, SAC, and TD3 within a comparison:

- observation type and image resolution;
- preprocessing (resize, normalization, frame stacking);
- CNN feature extractor architecture and output dimension (unless explicitly ablated);
- action space definition and action scaling;
- reward specification;
- episode termination and truncation rules;
- training map set and evaluation map set;
- evaluation seeds and number of evaluation episodes per seed;
- total environment interaction budget (where practical).

### 7.3 Evaluation Metrics

| Metric | Definition |
| --- | --- |
| **Success Rate** | Fraction of evaluation episodes that reach the destination / satisfy the success criterion. |
| **Collision Rate** | Fraction of evaluation episodes terminated by a collision. |
| **Out-of-Road Rate** | Fraction of evaluation episodes in which the vehicle leaves the drivable area. |
| **Average Episode Reward** | Mean cumulative reward per evaluation episode. |
| **Episode Length** | Mean number of environment steps per evaluation episode. |
| **Training Time** | Wall-clock and environment-step cost to reach the reported checkpoint. |
| **Inference Performance** | Policy forward-pass latency and/or evaluation throughput (steps per second). |
| **Generalization Gap** | The difference between in-distribution and out-of-distribution performance, reported per metric. |

Generalization gap is reported as:

```text
Generalization Gap (metric) = Metric_training_maps − Metric_unseen_maps
```

For rates and rewards, a larger positive gap indicates worse transfer. The exact sign
convention, aggregation method, and confidence intervals must be stated alongside results.

### 7.4 Evaluation Protocol

- Evaluate each trained model on a fixed, frozen set of held-out maps and scenarios.
- Use multiple random seeds for training and for evaluation, and report mean ± standard
  deviation.
- Report results per map regime (single-map training vs. multi-map training) and per
  algorithm.
- Include unsuccessful runs and negative results in the report.
- Distinguish training performance, validation performance, and generalization performance;
  never present training reward as evidence of driving competence.

### 7.5 Threats to Validity

- **Simulator bias.** MetaDrive's dynamics and rendering are simplified relative to the real
  world; conclusions are simulator-specific.
- **Compute constraints.** Limited seeds or interaction budgets can widen confidence
  intervals and make small differences inconclusive.
- **Hyperparameter sensitivity.** Off-policy (SAC, TD3) and on-policy (PPO) methods have
  different tuning requirements; matched budgets may advantage one family. Tuning protocol
  must be reported.
- **Observation aliasing.** Low camera resolution or aggressive resizing can remove
  information needed for safe control, confounding algorithm comparisons with perception
  limits.

---

## 8. Experimental Design Principles

These principles are mandatory for all experiments recorded in this repository.

1. **Consistent evaluation environments.** When comparing algorithms, every algorithm is
   evaluated on the same environments, seeds, and episode budgets.
2. **Separate training and testing maps.** Maps used for evaluation must never appear in
   training. Model selection uses validation maps, not the final test maps.
3. **Record random seeds.** Every run stores its seed(s) for the environment, action sampling,
   network initialization, and any stochastic preprocessing.
4. **Save experiment configurations.** The full configuration used for a run is persisted
   alongside its results, not only in shell history.
5. **Save model checkpoints.** Checkpoints are stored per run with enough metadata to
   reconstruct the evaluation command.
6. **Track training duration and computational resources.** Record wall-clock time,
   environment steps, hardware (CPU/GPU model), and memory where available.
7. **Change one variable at a time.** Avoid modifying multiple experimental variables
   simultaneously; when a combined change is unavoidable, state it explicitly.
8. **Report unsuccessful experiments.** Failed runs, diverged training, and negative results
   are documented rather than hidden.
9. **Distinguish training from generalization performance.** In-distribution and
   out-of-distribution results are reported separately and never conflated.
10. **Document deviations from reproduced research.** If an implementation departs from a
    published paper (reward shaping, network size, hyperparameters, observation pipeline),
    the deviation is recorded.

---

## 9. Current Project Status

This section is based on a direct inspection of the repository and its environment. It
records only what was verified.

### 9.1 Verified Environment

| Item | Verified state |
| --- | --- |
| Repository | Git repository, branch `master`, **no commits yet** |
| Working directory | `/mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind` |
| Python | `3.10.22` (uv-managed interpreter) |
| Virtual environment | `.venv/` exists, created with uv, **no `pip` module installed inside it** |
| uv | `0.13.9` available on `PATH` |
| MetaDrive | `metadrive-simulator 0.4.3`, installed as an editable package from `./metadrive` |
| MetaDrive source clone | Present at `./metadrive` (commit `fe54b033`), Git-ignored |
| MetaDrive imports | Verified (`import metadrive` resolves to the local editable package) |
| MetaDrive assets | **Not verified.** `~/.metadrive` does not exist and `metadrive/metadrive/assets/version.txt` was not confirmed |
| PyTorch | **Not installed** |
| Stable-Baselines3 | **Not installed** |
| TensorBoard | **Not installed** |
| Gymnasium / NumPy / OpenCV / Panda3D | Installed (`1.4.0` / `2.2.6` / `5.1.0.95` / `1.10.16`) |

### 9.2 Component Status

| Component | Status | Evidence / notes |
| --- | --- | --- |
| Repository skeleton | **Completed** | Directories created; all currently empty |
| Python 3.10 environment | **Completed** | `.venv` with Python `3.10.22` |
| uv environment management | **Completed** | uv `0.13.9` available; environment exists |
| MetaDrive installation | **Completed** | `metadrive-simulator 0.4.3`, editable install |
| MetaDrive asset download | **Not Started** | No verified asset directory in the local home directory |
| Simulator smoke test | **In Progress** | `test_environment.py` exists (untracked); uses `use_render=True`; **not verified to run successfully** |
| PyTorch installation | **Not Started** | Package absent |
| Stable-Baselines3 installation | **Not Started** | Package absent |
| TensorBoard installation | **Not Started** | Package absent |
| MetaDrive Gymnasium wrapper | **Not Started** | `environments/` is empty |
| RGB camera observation pipeline | **Not Started** | No observation code exists |
| Image preprocessing | **Not Started** | No preprocessing code exists |
| CNN feature extractor | **Not Started** | `models/` is empty |
| PPO implementation | **Not Started** | `algorithms/` does not exist |
| SAC implementation | **Not Started** | `algorithms/` does not exist |
| TD3 implementation | **Not Started** | `algorithms/` does not exist |
| Training pipeline | **Not Started** | `training/` is empty |
| Checkpoint management | **Not Started** | No code exists |
| Evaluation and metrics | **Not Started** | `evaluation/` is empty |
| Generalization experiments | **Not Started** | `experiments/` is empty |
| Configuration system | **Not Started** | `configs/` is empty; no config schema exists |
| Automated tests | **Not Started** | No `tests/` directory |
| Dependency manifest / lockfile | **Not Started** | No `requirements.txt`, `pyproject.toml`, or `uv.lock` |
| Documentation | **Completed** | This README |

**Explicit clarifications.** PPO, SAC, TD3, the CNN extractor, and RGB observation
integration have **not** been implemented. The presence of the MetaDrive simulator and a
smoke-test script does not constitute a working visual driving pipeline.

---

## 10. Installation and Usage

### 10.1 Prerequisites

- Linux (the environment documented here is Linux)
- Python 3.10 available through uv
- Git, plus network access for MetaDrive assets
- A display or virtual framebuffer for rendering (`test_environment.py` uses
  `use_render=True`)

> The repository does not yet contain `requirements.txt`, `pyproject.toml`, or `uv.lock`.
> The commands below reproduce the current environment from source rather than installing a
> pinned, reproducible dependency set.

### 10.2 Environment Setup (current, verified approach)

```bash
# From the repository root
uv venv --python 3.10
source .venv/bin/activate

# Install MetaDrive from the local clone (editable)
# The clone is expected at ./metadrive and is Git-ignored.
uv pip install -e ./metadrive
```

MetaDrive's own dependency metadata pulls in Panda3D, Gymnasium, NumPy, and OpenCV. The
verified environment matches this: those packages are present, while PyTorch,
Stable-Baselines3, and TensorBoard are not.

### 10.3 Downloading MetaDrive Assets

MetaDrive requires external assets for rendering and maps. The asset downloader ships with
the simulator:

```bash
python -m metadrive.pull_asset
```

Add `--update` to force re-download. **Asset availability has not been verified in this
repository**; run this command before attempting any simulator execution.

### 10.4 Installing the Remaining Planned Dependencies

The following are **planned** and are not yet installed or pinned:

```bash
# Planned: core ML dependencies
uv pip install torch torchvision
uv pip install stable-baselines3
uv pip install tensorboard
```

Select the appropriate PyTorch build for the target hardware. Record the exact versions used
in every experiment until a lockfile exists.

### 10.5 Verifying the Installation

Check that the simulator and the supporting libraries import:

```bash
python -c "import metadrive, gymnasium, numpy, cv2; print('imports ok')"
```

Run the existing smoke test:

```bash
python test_environment.py
```

`test_environment.py` creates a rendered `MetaDriveEnv` with 10 scenarios, resets it, samples
random actions for up to 1000 steps, and resets on termination. Because it enables rendering,
it requires a working display. It is a manual smoke test and does **not** validate the DRL or
vision pipeline.

**Verified status:** the `import metadrive` check succeeds. The MetaDrive asset download and
the full smoke-test execution have **not** been verified, and the smoke test has not been
converted into an automated test.

### 10.6 Usage (planned)

The following commands are **planned interfaces**, not currently available. They are listed
to document the intended workflow and will be updated as modules are implemented.

```bash
# Planned: train a single algorithm
python -m training.train --config configs/experiments/single_map/ppo.yaml --seed 0

# Planned: evaluate a checkpoint on held-out maps
python -m evaluation.evaluate --checkpoint results/<run>/best_model.zip \
    --config configs/experiments/unseen_maps/eval.yaml --seeds 0 1 2

# Planned: run the generalization benchmark
python -m evaluation.generalization --suite single_map multi_map --seeds 0 1 2
```

None of these modules exist. Do not expect these commands to work in the current repository
state.

---

## 11. Development Guidelines

- **Modular Python code.** Each component (simulator integration, observation handling,
  feature extraction, algorithms, training, evaluation) is isolated behind a clear interface.
- **Type hints where appropriate.** Public functions and class attributes should be typed.
- **Docstrings for important classes and functions.** Document inputs, outputs, tensor shapes,
  units, and expected value ranges.
- **No duplicated implementations.** Shared preprocessing, reward handling, and evaluation
  logic lives in one place and is reused across algorithms.
- **Configuration separate from implementation.** Hyperparameters, environment settings, map
  sets, seeds, and paths belong in `configs/`, not in source code.
- **Reproducible random seeds.** Seed Python, NumPy, PyTorch, the environment, and action
  sampling explicitly.
- **Tests for critical components.** Prioritize tensor-shape checks, wrapper contract tests,
  preprocessing determinism, and metric correctness.
- **Third-party code stays out of the main repository.** Keep the MetaDrive clone Git-ignored
  and consume it as a dependency.
- **Never commit** virtual environments, generated checkpoints, TensorBoard runs, or large
  training artifacts.
- **Document architectural decisions.** Significant choices — observation resolution, frame
  stacking, reward handling, network size — should be recorded with their rationale.

### Repository Hygiene Items

The following were observed and should be resolved before implementation expands:

1. `.gitignore` currently ignores `models/`, which conflicts with using it for network
   source code. Source modules should be tracked while binary artifacts remain ignored.
2. No dependency manifest or lockfile exists; environments cannot yet be reproduced exactly.
3. The repository has no initial commit.
4. `test_environment.py` sits at the repository root and should eventually be replaced by
   proper tests under `tests/` or moved into `scripts/`.

---

## 12. Reproducibility

Every reported result should be reproducible from the repository plus recorded metadata. The
minimum record for a run is:

- source revision (commit hash) and dirty-tree state;
- full resolved configuration;
- Python and package versions (interpreter, MetaDrive, PyTorch, Stable-Baselines3);
- all random seeds;
- hardware (CPU/GPU model, driver/CUDA version where applicable);
- training map set and evaluation map set (including how maps were generated);
- total environment steps, wall-clock training time, and evaluation episode count;
- checkpoint path and checksum.

Results reported in the README or associated reports must state the number of seeds, the
aggregation method, and the dispersion (standard deviation or confidence interval).

---

## 13. Contributing and Reporting

This is a research project under active development. Contributions should:

- keep changes scoped and consistent with the component boundaries above;
- include tests for new environment, preprocessing, or metric logic;
- avoid mixing algorithmic changes with infrastructure changes in one commit;
- document any deviation from the planned architecture.

When reporting an experiment, include the configuration, seed(s), and the exact evaluation
command. Unsuccessful runs are welcome and should be included in experiment records.

---

## 14. License

No license file is present in the repository at the time of writing. Licensing terms are
therefore **unspecified**. Until a license is added, do not assume permission to reuse,
modify, or redistribute this code.

Note that the bundled MetaDrive source clone carries its own license
(`metadrive/LICENSE.txt`) and is a separate third-party project.

---

## 15. Acknowledgements

- [MetaDrive](https://github.com/metadriverse/metadrive) — the driving simulator used for all
  experiments.
- [Gymnasium](https://gymnasium.farama.org/) — environment interface standard.
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — reference DRL algorithm
  implementations.
- [PyTorch](https://pytorch.org/) — deep learning framework.
- The authors of PPO, SAC, and TD3, whose papers define the algorithms under comparison.
