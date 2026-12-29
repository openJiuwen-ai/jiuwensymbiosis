# JiuwenSymbiosis English Documentation

> This page indexes every page under `docs/en/`. The [Chinese documentation](../zh/README.md) is authoritative;
> English follows the same paths. Categories, scope and maintenance rules are described in the
> [documentation hub](../README.md).

## Reading paths

1. New to the project: start with [Installation and Quick Start](tutorial/01-quick-start.md) and run one task with `--mock` in under 30 minutes.
2. Bringing up your own robot: read [Port a Robot Hardware Adapter](how-to/port-hardware-adapter.md), then look up the [Robot Adapter Reference](reference/adapter-reference.md).
3. Looking up an interface or a configuration key: go straight to [Reference](#reference), order does not matter.

## Tutorial

Learn in order; each page runs on its own.

- [Installation and Quick Start](tutorial/01-quick-start.md) — run the first command without a robot, GPU, or real LLM
- [Build Your First Robot Adapter](tutorial/02-build-first-adapter.md) — implement an adapter the planner can call

## How-to guides

Steps aimed at a concrete goal; look them up by task. See [how-to/README.md](how-to/README.md) for how to read this category.

- [Port a Robot Hardware Adapter](how-to/port-hardware-adapter.md) — turn a working mock adapter into real hardware, seven-step flow included
- [Simulation guide: install, assets and startup](how-to/simulation-guide.md) — install Genesis / MuJoCo, prepare assets, operate and integrate
- [Arm Planning and Grasp Evidence](how-to/genesis-arm-planning.md) — cuRobo arm planning and named gripper configuration
- [Use remote HTTP vision and speech services](how-to/remote-inference.md) — deploy detection and ASR/TTS on separate inference servers
- [Prepare and audit robot collision models](how-to/audit-robot-models.md) — prepare URDF resources and run fail-closed model admission
- [Calibrate Hand-Eye Geometry](how-to/calibrate-hand-eye.md) — collect, solve, inspect and re-verify a hand-eye calibration
- [Calibrate an SO-101 with a Fixed Camera](how-to/calibrate-so101-hand-eye.md) — the eye-to-hand procedure for an SO-101
- [Configure and Use the GUI](how-to/configure-gui.md) — install, launch and operate the browser GUI
- [Add a GUI plugin](how-to/add-gui.md) — extend the workbench through the plugin contract
- [Switch between Python Core and Rust Core](how-to/switch-agent-core.md) — select a backend and verify the switch
- [Configure and use logging](how-to/configure-logging.md) — verbosity for Symbiosis and openjiuwen, plus migration
- [Record and Replay Execution Traces](how-to/use-tracing.md) — enable TraceRail and replay a run
- [Use the Trace Feedback Loop](how-to/use-trace-feedback.md) — cluster traces into reproducible issues and patch proposals
- [Spatial Memory Guide](how-to/spatial-memory.md) — persistent RGB-D evidence, entities and follow-up view tasks

## Reference

Lookup pages; code is the source of truth for contracts and parameters. See
[reference/README.md](reference/README.md) for how to read this category.

- [Robot Environment, Capability, and Tool API Reference](reference/robot-api.md) — capability vocabulary, action contracts and tool contracts
- [Standalone instruments](reference/instruments.md) — direct and MCP access, resource locks and recovery
- [Robot Adapter Reference](reference/adapter-reference.md) — stable adapter contracts, parameters and implementation locations
- [Agent and Framework API Reference](reference/framework-api.md) — Agent, session and public export signatures
- [Command-Line Reference](reference/cli.md) — every console entry point and its parameters
- [Complete Agent Configuration Reference](reference/agent-config.md) — grouped configuration keys and defaults
- [Agent Configuration Examples](reference/agent-config-example.md) — a minimal configuration and a complete one
- [JiuwenSymbiosis Feature Matrix](reference/feature-matrix.md) — implemented capabilities, built-in adapters and enabling conditions
- [Execution Tracing Reference](reference/tracing.md) — trace fields, events and replay contracts
- [Trace Feedback Reference](reference/trace-feedback.md) — CLI parameters, exit codes, clustering rules and templates
- [Piper Coordinates, Safety Bounds, and Migration](reference/piper-coordinates.md) — the coordinate contract after the tool-offset fix

## Explanation

Understand the design tradeoffs and runtime mechanisms.

- [Architecture](explanation/architecture.md) — seven layers, two-tier planning, capability gating and key principles
