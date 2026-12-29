# JiuwenSymbiosis

English | [中文](README.zh.md)

JiuwenSymbiosis is an embodied-agent framework built on openjiuwen for adapting one safe, auditable Agent workflow to different robot bodies.

## Core Features

- **Body agnostic**: one shared action vocabulary (`ActionSpec`) plus capability gating behind an adapter — robot geometry and vendor SDKs stay out of Agent workflows, so a new body needs a YAML config and six adapter modules.
- **Composed, not scripted**: the planner composes a task from action contracts and skills, and re-plans when the observed state conflicts with the next step's pre-conditions instead of replaying a fixed sequence.
- **Execution memory**: action contracts book and invalidate state (target locations, `payload.held`) as they run, so the planner always knows what is known; absent state is treated as unknown, never as false.
- **Safety loop**: motion-bound checks, failure recovery, visual feedback, and execution diagnosis wrap every physical execution, and only capabilities present on both the API and the environment become tools.
- **Auditable execution**: a reusable perception pipeline (open-vocabulary detection, depth, pixel-to-base projection, calibration) plus structured traces, kept frames, replay, and feedback analysis make each run reproducible and diagnosable.

Reachability reasoning, active search, the real-time tracking servo, and the skill library are described in the [architecture explanation](docs/en/explanation/architecture.md).

## Architecture

![JiuwenSymbiosis architecture](docs/images/architecture-layers.en.svg)

The runtime forms a **Perceive → Plan → Execute → Observe → Feedback** loop. The six layers group responsibilities. Skills and state inform planning. Rails react to tool calls, model calls and exceptions. Ordinary tools dispatch through the API, Env and driver. Tracking uses a separate servo path. See the [architecture guide](docs/en/explanation/architecture.md).

## Related Documentation

- [Documentation](docs/README.md) / [English index](docs/en/README.md) — tutorials, how-to guides, API reference, and explanations
- [Examples](examples/README.en.md) — hardware-free Mock and real-hardware examples
- [Feature Matrix](docs/en/reference/feature-matrix.md) — built-in adapter and capability status
- [Design records](design/README.md) — implemented and proposed designs with their tradeoffs
- [Contributing](CONTRIBUTING.md) — development, testing, and contribution workflow

## Requirements

| Dependency | Version or requirement |
| --- | --- |
| Operating system | Ubuntu 22.04 (currently verified platform) |
| Python | `>=3.11,<3.14`; the SO-101 adapter requires Python 3.12 |
| Core | `openjiuwen==0.1.17` for per-tool deadlines and agent-owned tool registration and cleanup; other versions follow `[project.dependencies]` in `pyproject.toml` |
| Vision/GPU | The `[full]` extra uses the CUDA 13.0 build of PyTorch 2.11.0 and needs a CUDA 13.0-compatible NVIDIA driver ([release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-13-0)) |
| Real hardware | Prepare the adapter's CAN/serial bus, camera, calibration, vendor SDK, and validated safety bounds |

## Installation

```bash
git clone https://gitcode.com/openJiuwen/jiuwensymbiosis.git
cd jiuwensymbiosis
conda create -n jiuwensymbiosis python=3.12
conda activate jiuwensymbiosis
python -m pip install -e .
```

Install only the optional capabilities you need:

```bash
python -m pip install -e ".[dev]"       # Tests and development tools
python -m pip install -e ".[instruments]"  # Standalone instruments, optional for robots
python -m pip install -e ".[piper]"     # Piper SDK
python -m pip install -e ".[reach]"     # pinocchio: URDF reachability judge (Piper with urdf_path)
python -m pip install -e ".[so101]"     # SO-101 / LeRobot; Python 3.12
python -m pip install -e ".[cruzr]"     # Cruzr dual-arm (pinocchio arm IK; rclpy from the ROS workspace, not a pip dep)
python -m pip install -e ".[voice]"     # ASR and audio capture
python -m pip install -e ".[gui]"       # Existing workbench GUI (NiceGUI browser UI)
python -m pip install -e ".[calib]"     # Hand-eye calibration
python -m pip install -e ".[full]" \
  --extra-index-url https://download.pytorch.org/whl/cu130  # Vision/GPU stack
```

See [Installation and Quick Start](docs/en/tutorial/01-quick-start.md) for combined extras and pinned runtime dependencies.

The workbench supports Genesis and MuJoCo as selectable simulation backends. Backend installation,
external Jumper/Microduck assets, manual and Agent control, and startup/shutdown are documented in the
[Simulation Guide](docs/en/how-to/simulation-guide.md).

The unified launcher selects a GUI plugin; this repository currently ships `workbench`:

```bash
jiuwensymbiosis-gui --list-guis
jiuwensymbiosis-gui --gui workbench
# Equivalent module entry point
python -m jiuwensymbiosis_gui --gui workbench
```

The `.[gui]` extra installs the workbench's dependencies. A separately distributed GUI plugin
is installed with its own documented dependencies in the same Python environment, then selected
with `--gui <key>`.

## Built-in Adapters

| Adapter | Status | Main capabilities | Optional dependencies |
| --- | --- | --- | --- |
| Piper | Built-in real adapter | 6-DoF motion, parallel gripper, eye-in-hand RealSense vision | `[piper]`; add `[full]` for vision |
| SO-101 | Built-in real adapter | 5-DoF motion, parallel gripper, eye-to-hand RealSense vision | Python 3.12 + `[so101]`; add `[remote,camera]` for HTTP detection and RealSense; run the detector service in `[full]`/`[vision-server]` |
| Cruzr | Built-in real adapter | Mobile dual-arm (base + lift + waist), paddle grasp, waist/head dual cameras | `[cruzr]`; add `[full]` for vision; requires sourcing the ROS workspace at runtime |

`MockArmEnv` remains available as a built-in in-memory simulation Env and powers `--mock` (Piper only), but it is not a hardware adapter.

SCARA and suction are supported extension contracts, but this repository does not currently ship a hardware-accepted built-in adapter for them. See the [Feature Matrix](docs/en/reference/feature-matrix.md) for exact activation conditions.

## Quick Start

Two hardware-verified runs. Fill in your own ports, serials, and endpoints in the config first, and accept the safety bounds.

SO-101 — table-top pick and place:

```bash
python examples/run_task.py \
  --config configs/robots/so101/so101.yaml \
  --query "Put the banana on the plate." \
  --api-key "$OPENJIUWEN_API_KEY"
```

Cruzr — UBTECH's wheeled humanoid, mobile transport (source the ROS 2 + Cruzr workspace first):

```bash
python examples/run_task.py \
  --config configs/robots/cruzr/cruzr.yaml \
  --query "Carry the white box on top of the brown box to the white table with the banana on it." \
  --api-key "$OPENJIUWEN_API_KEY"
```

`examples/run_task.py` is the generic task entry point: `--config` picks the robot (the YAML's top-level `adapter:` field selects it from the registry) and `--query` (or `--voice`) supplies the task, which is not stored in the config. `--mock` provides a dry run with a simulated Piper arm; for other adapters it exits with code 2 before device binding. Full prerequisites for each run are in [Examples](examples/README.en.md); see [Configuration Directory](configs/README.md) for the layout of `configs/`.

To change the agent backend, see [Switch between Python Core and Rust Core](docs/en/how-to/switch-agent-core.md).

When writing a Python entry point, call `clear_proxy_env()` before importing `openjiuwen` or modules that import it. The bundled CLI and examples already do this.

## License

This project is licensed under the [Apache License 2.0](LICENSE).

This product serves solely as a workflow orchestration tool and does not embed any AI model capabilities. When users integrate AI models for specific business scenarios, they shall bear full responsibility for compliance obligations under the EU AI Act and other relevant regulatory frameworks.

Offline spatial evidence: install `.[spatial-memory]`, or add `.[spatial-memory-appearance]` for local descriptors. [Usage](docs/en/how-to/spatial-memory.md)
