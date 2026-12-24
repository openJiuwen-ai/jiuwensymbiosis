# Compare Agent Core backends

Symbiosis runs in Python with either Core. The default uses `openjiuwen==0.1.17`. With `SYMBIOSIS_CORE_BACKEND=rust`, stepagent invokes the native extension through `openjiuwen_py.single_agent.ReActAgent`. The model callbacks, robot actions and rails can still run in Python. Fastagent has its own planning and dispatch path, so measure it separately.

## Host

Build `openjiuwen-py` separately from `crates/ffi/py` in [agent-core-rust](https://gitcode.com/openJiuwen/agent-core-rust) for the target platform and Python ABI. Symbiosis omits this optional binding from its package-index dependencies in `pyproject.toml` because version `0.1.0` alone cannot identify the required FFI implementation.

The board run used `3bf6bb87befa90e7c1822940d85c2ee850386a85` with local changes. The bundle script recorded `9be43540fecda6a7e8830c9ec073841d8b828f905e62ec8153b68cfa1a2617f3` in `rust-source.sha256`. Checking out the commit alone cannot reproduce that snapshot. Retain the source snapshot and wheel for repeat runs. For other builds, run the contract checks below on both backends before comparing them.

In a Symbiosis development environment with maturin, run the following from the repository root to install the bindings in an isolated directory.

```bash
out=outputs/rust-agent-core/host
mkdir -p "$out"
maturin build --locked --release --interpreter "$(command -v python)" \
    --manifest-path ../agent-core-rust/crates/ffi/py/Cargo.toml -o "$out"
python -m pip install --no-deps --no-index --target "$out/bindings" "$out"/openjiuwen_py-*.whl
export PYTHONPATH="$PWD/$out/bindings${PYTHONPATH:+:$PYTHONPATH}"
for backend in python rust; do
    SYMBIOSIS_CORE_BACKEND="$backend" python -m pytest -q \
        tests/unit_tests/agent/test_core_behavior_contracts.py tests/unit_tests/agent/test_abstractions.py \
        tests/unit_tests/scripts/test_mock_piper_motion.py
done
python scripts/benchmark_agent_core.py --warmup 5 --iterations 50 --output "$out/benchmark.json"
```

Select the backend before import. Start a fresh process to change it. When Rust fails to import, check the original import error for missing dependencies, incompatible native code or missing binding interfaces. There is no automatic fallback.

## RoboPi

The bundle targets a Linux build host and an OpenHarmony ARM64 board with CPython 3.12. It uses the board's existing `/data/jiuwen/venv/bin/python`, `/sys_prod/robot/out/lib/libpython3.12.so.1.0` and third-party dependencies. The tests use pytest and pytest-asyncio. The `openjiuwen==0.1.17` wheel metadata specifies `numpy!=2.4.0`, which excludes only that release. Check which version the board loads.

Set `OHOS_NDK` to the SDK's `openharmony/native` directory. The build script snapshots the Rust working tree, including uncommitted source, and builds a release extension with `panic=abort`. A native panic can end the process. The archive contains Symbiosis, both Core implementations, json-repair, offline tests and file checksums. Building it does not access the board.

The bundle records installed Python Core and json-repair versions and license files in `python/WHEELS.json`. Packaging verifies wheel checksums and stops on missing license files. The `rust/CARGO-LICENSES.json` inventory uses locked Cargo metadata and OHOS target build records to list package names, versions, licenses and paths relative to the archive root. It excludes host-only build tools. The Rust project's original LICENSE and third-party notice are in `rust/`. For crates without separate license files, verify the specific upstream release and supplement the repository's `Open_Source_Software_Notice.txt` before rebuilding.

```bash
rustup target add aarch64-unknown-linux-ohos
bash scripts/build_ohos_core_bundle.sh ../agent-core-rust
hdc list targets -v
export TARGET='replace-with-board-serial'
out=outputs/rust-agent-core/board
dir="/data/local/tmp/jiuwen-core-$(date +%Y%m%d-%H%M%S)"
hdc -t "$TARGET" shell "umask 077 && mkdir '$dir'"
hdc -t "$TARGET" file send "$out/core-ohos.tar.gz" "$dir/core-ohos.tar.gz"
hdc -t "$TARGET" shell "cd '$dir' && sha256sum core-ohos.tar.gz"
cat "$out/core-ohos.tar.gz.sha256"
```

Check that both hashes agree before extracting. The launcher configures the module paths, home, temporary directory and libpython preload for its own process. The pytest commands load only the asyncio plugin to avoid conflicts with system ROS plugins.

```bash
hdc -t "$TARGET" shell "cd '$dir' && tar -xzf core-ohos.tar.gz"
for backend in python rust; do
    hdc -t "$TARGET" shell "cd '$dir' && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SYMBIOSIS_CORE_BACKEND=$backend \
        sh run.sh -m pytest -p pytest_asyncio.plugin -q tests/unit_tests/agent tests/unit_tests/scripts"
done
hdc -t "$TARGET" shell "cd '$dir' && sh run.sh scripts/benchmark_agent_core.py \
    --warmup 5 --iterations 50 --output ../outputs/benchmark.json"
hdc -t "$TARGET" file recv "$dir/outputs/benchmark.json" "$out/benchmark.json"
```

## Check simulated motion receipts

The Piper CLI mock reads back its state after `home` and `goto_xyzr`. A confirmed target returns `ok=true`, `goal_reached=true`, `evidence="simulated"` and `actual_pose`. A position or requested yaw mismatch sets `goal_reached=false`. Missing feedback sets `ok=false`, `goal_reached=null` and `skip_recovery` to prevent automatic recovery triggered by readback failure alone. Simulated feedback cannot establish that a physical arm reached its target.

For live inference, record the tool sequence, model turns, final observation and task wall time separately. Internal readback does not count as a model call to `get_pose`. If the prompt requests a final observation, count earlier queries separately. The CLI's `--mock` also selects a scripted model. Configure a live model separately for the mock session.

## Measurements

Each backend runs in a fresh process. Each task builds and closes an agent through `run_robot_task`, reusing a mock arm session and scripted model. The script checks three model requests, two ordered `goto_xyzr` calls, both receipts and the final answer. Safety checks remain enabled. Tracing and visual feedback are off. This workload requires no hardware or live inference.

| Field | Definition |
| --- | --- |
| `cold_start_ms` | Process launch to mock session readiness, with normal OS file caching |
| `first_task_ms` | First complete task in the process |
| `samples_ms`, `p50_ms`, `p95_ms` | Raw samples after the first task and warmups, median and nearest-rank P95 |
| `peak_rss_kib` | Peak resident memory of the worker through task completion, including startup |
| `rust_over_python` | Rust divided by Python. Values below one indicate lower latency or memory use. |

The default runs Python first. For repeated comparisons, alternate the order with `--backend python` and `--backend rust`, saving a separate JSON report for each process. Take medians for process metrics and pool each backend's `samples_ms` for latency percentiles. Check `symbiosis_path`, `core_path` and `native_extension` to verify which code ran.
