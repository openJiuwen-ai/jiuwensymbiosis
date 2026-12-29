# Installation and Quick Start

> Category: Tutorial. Initialize a JiuwenSymbiosis Agent without a robot, GPU, or real LLM.

## 1. Prepare Python

Ubuntu 22.04 is the verified platform. Use Python `>=3.11,<3.14`; the SO-101 adapter requires Python 3.12.

```bash
git clone https://gitcode.com/openJiuwen/jiuwensymbiosis.git
cd jiuwensymbiosis
conda create -n jiuwensymbiosis python=3.12
conda activate jiuwensymbiosis
python -m pip install --upgrade pip
python -m pip install -e .
```

## 2. Run the Piper Mock Agent

```bash
python examples/run_task.py \
  --config configs/robots/piper/piper.yaml \
  --mock \
  --max-iter 1 \
  --no-visual-feedback \
  --workspace /tmp/jiuwensymbiosis-demo \
  --query "Pick up the black box and place it on the white box."
```

The command uses `MockArmEnv` and the offline `MockModelClient`. It initializes a `RobotSession`, builds the Agent,
registers tools for skill discovery and on-demand reading, performs one model turn, and never connects to CAN, a camera, a detector, or a
model endpoint.

`examples/run_task.py` is the generic task entry point: `--config` picks the robot (the YAML's top-level `adapter:` field selects it from the registry), and `--query` (or `--voice`) supplies the task. `--mock` simulates Piper only. Selecting another adapter with this flag exits with code 2 before device binding.

## 3. Verify the result

The final result should contain:

```text
"mock: no real model, task skipped"
```

The process exits with status `0`. This is an Agent wiring smoke test: the fixed offline model intentionally returns a
final answer without calling robot tools, so Mock mode does not claim that physical manipulation succeeded.

## 4. Keep proxy imports safe

HTTP proxy environment variables can break local vLLM and detector calls. In a custom Python entry point, clear them
before importing `openjiuwen` or any module that imports it:

```python
from jiuwensymbiosis.utils.proxy import clear_proxy_env

clear_proxy_env()

# Import openjiuwen or the remaining JiuwenSymbiosis Agent modules below.
```

The bundled CLI and examples already perform this step.

## 5. Install optional capabilities

```bash
# Tests and development tools
python -m pip install -e ".[dev]"
python -m pip install -e ".[instruments]"  # Standalone instruments, optional for robots

# Vision and GPU dependencies
python -m pip install -e ".[full]" \
  --extra-index-url https://download.pytorch.org/whl/cu130

# Piper SDK
python -m pip install -e ".[piper]"

# pinocchio: URDF reachability judge (Piper with urdf_path)
python -m pip install -e ".[reach]"

# SO-101 / LeRobot (Python 3.12)
python -m pip install -e ".[so101]"

# Cruzr mobile dual-arm (Pinocchio arm IK; rclpy comes from the ROS workspace)
python -m pip install -e ".[cruzr]"

# ASR and audio capture
python -m pip install -e ".[voice]"

# Browser GUI
python -m pip install -e ".[gui]"

# Hand-eye calibration
python -m pip install -e ".[calib]"
```

Extras can be combined, for example `.[full,piper]` or `.[full,cruzr]`. `[so101]` uses LeRobot 0.7.x, which supports Pillow 13 and can combine with extras such as `[full]`, `[vision-server]`, `[simulator-scenes]`, or `[mujoco]`. `[genesis]` still pins NumPy 2.3.5 while LeRobot 0.7 requires NumPy<2.3, so install `[genesis]` and `[so101]` in separate environments. Commands containing `[full]` still require the
PyTorch CUDA 13.0 extra index shown above. Upgrading from a cu128 environment requires reinstalling
`torch`, `torchvision`, and `torchaudio` from the cu130 index (do not mix cu128/cu130 wheels) and a
driver compatible with CUDA 13.0 (see the [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-13-0)).
Verify with `python -c "import torch; print(torch.__version__, torch.version.cuda)"`.

Genesis / MuJoCo simulation uses a separate environment; installation, asset setup and operation are in the [Simulation Guide](../how-to/simulation-guide.md).

## 6. Install version-pinned runtime dependencies

[`requirements.txt`](../../../requirements.txt) pins the project's direct full-runtime dependencies, including the
vision/GPU stack. It is not a complete environment lock: transitive dependencies, development tools, and the Piper SDK
are not all pinned there. To install that runtime set and then the package itself without re-resolving dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

Before a first real-hardware run, validate the adapter connection, limits, E-stop, calibration, and workspace. Continue
with [Build Your First Robot Adapter](02-build-first-adapter.md) or the [GUI guide](../how-to/configure-gui.md).
