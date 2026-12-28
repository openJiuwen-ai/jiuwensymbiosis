# How-to guides

> This directory holds How-to pages: steps for "I want to get this done". They do not explain the design
> or duplicate parameter tables. See the [English documentation index](../README.md) for every page,
> the [Architecture](../explanation/architecture.md) page for tradeoffs, and
> [Reference](../reference/README.md) for contracts and parameters.

## Pick a page by goal

| Your goal | Start here |
|---|---|
| Replace a mock adapter with real hardware | [Port a Robot Hardware Adapter](port-hardware-adapter.md) |
| Run one task in simulation | [Simulation guide](simulation-guide.md) (see [Arm Planning and Grasp Evidence](genesis-arm-planning.md) for arm planning) |
| Move detection and speech onto separate servers | [Use remote HTTP vision and speech services](remote-inference.md) |
| Get a simulated model through collision admission | [Prepare and audit robot collision models](audit-robot-models.md) |
| Collect a hand-eye calibration | [Calibrate Hand-Eye Geometry](calibrate-hand-eye.md), [Calibrate an SO-101 with a Fixed Camera](calibrate-so101-hand-eye.md) |
| Work in the browser GUI | [Configure and Use the GUI](configure-gui.md) → [Add a GUI plugin](add-gui.md) |
| Change the Agent Core backend | [Switch between Python Core and Rust Core](switch-agent-core.md) |
| Change log verbosity | [Configure and use logging](configure-logging.md) |
| Record and replay a run | [Record and Replay Execution Traces](use-tracing.md) → [Use the Trace Feedback Loop](use-trace-feedback.md) |
| Use persistent spatial evidence | [Spatial Memory Guide](spatial-memory.md) |

## Maintenance

- A new How-to page needs an English counterpart at the same path, and both must be registered in their `README.md`.
- Commands must be copy-pasteable; steps that need real hardware must state their prerequisites.
- Keep parameter tables, field meanings and exit codes in `../reference/`; this directory answers "how".
