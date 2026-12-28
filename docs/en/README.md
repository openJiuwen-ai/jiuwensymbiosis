# JiuwenSymbiosis Documentation

English | [中文](../README.md)

This is the English documentation index. Chinese pages under `docs/zh/` are the authoritative source, and English
pages follow the same paths and user tasks.

## Reading Paths

- First use: complete [Installation and Quick Start](tutorial/01-quick-start.md).
- Build an adapter without hardware: follow [Build Your First Robot Adapter](tutorial/02-build-first-adapter.md).
- Connect vendor SDKs, cameras, and end effectors: use [Port a Robot Hardware Adapter](how-to/port-hardware-adapter.md).
- Look up support status, fields, and APIs: use the Reference pages.
- Understand system boundaries and call paths: read the Architecture explanation.

## Tutorial

- [Installation and Quick Start](tutorial/01-quick-start.md)
- [Build Your First Robot Adapter](tutorial/02-build-first-adapter.md)

## How-to Guides

- [Check the Final State of a Task](how-to/check-task-outcomes.md)
- [Switch between Python Core and Rust Core](how-to/switch-agent-core.md)
- [Calibrate Hand-Eye Geometry](how-to/calibrate-hand-eye.md)
- [Calibrate an SO-101 with a Fixed Camera](how-to/calibrate-so101-eye-to-hand.md)
- [Configure the GUI](how-to/configure-gui.md)
- [Simulation Guide: Assets and Running Simulations](how-to/simulaiton-guide.md)
- [Spatial survey evidence](how-to/spatial-memory.md)
- [Use Remote HTTP Vision and Speech](how-to/remote-inference.md)
- [Add a GUI Plugin](how-to/add-gui.md)
- [Configure and Use Logging](how-to/configure-logging.md)
- [Port a Robot Hardware Adapter](how-to/port-hardware-adapter.md)
- [Use the Trace Feedback Loop](how-to/use-trace-feedback.md)
- [Record and Replay Execution Traces](how-to/use-tracing.md)

## Reference

- [Robot Adapter Reference](reference/adapter-reference.md)
- [Piper Coordinates, Safety Bounds and Migration](reference/piper-coordinates.md)
- [Feature Matrix](reference/feature-matrix.md)
- [Command-Line Reference](reference/cli.md)
- [Agent and Framework API Reference](reference/framework-api.md)
- [Complete Agent Configuration Reference](reference/agent-config.md)
- [Robot Environment, Capability, and Tool API Reference](reference/robot-api.md)
- [Execution Tracing Reference](reference/tracing.md)
- [Arm Planning and Grasp Evidence](how-to/genesis-arm-planning.md)
- [Audit Robot Collision Models](how-to/audit-robot-models.md)

## Explanation

- [JiuwenSymbiosis Architecture](explanation/architecture.md)

Contribution workflow is documented in [CONTRIBUTING.md](../../CONTRIBUTING.md); internal implementation records live
under [design/](../../design/).
