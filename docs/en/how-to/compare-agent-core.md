# Compare Agent Core backends

Symbiosis runs in Python with either Core. The default uses `openjiuwen==0.1.17`. With `SYMBIOSIS_CORE_BACKEND=rust`, stepagent invokes the native extension through `openjiuwen_py.single_agent.ReActAgent`. The model callbacks, robot actions and rails can still run in Python. Fastagent has its own planning and dispatch path, so measure it separately.

## Host

Build `openjiuwen-py` separately from `crates/ffi/py` in [agent-core-rust](https://gitcode.com/openJiuwen/agent-core-rust) for the target platform and Python ABI. Symbiosis omits this optional binding from its package-index dependencies in `pyproject.toml` because version `0.1.0` alone cannot identify the required FFI implementation.

The board comparison used `e1b3c911638cf2e655a4d4ea0f16258ccd228a38`. The original `rust-source.sha256` covered 1,742 files (`dfb349221192c8aecccca538d84eed95c84bd2fa99b87e9723eab9485706def3`). The current script also snapshots the Rust project's `Open_Source_Software_Notice.txt`. For the same checkout this gives 1,743 files and digest `35d6c5108b6f3643b7fa8bfefbbfc0ef2ef7f9e149861044ce89f3cb69b46fb4`. Retain the snapshot and wheel. For other builds, run the contract tests below on both backends.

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

### License inventory

`python/WHEELS.json` records the installed Python Core and json-repair versions and license files. Packaging checks the wheel RECORD hashes and rejects linked files and missing licenses. `rust/CARGO-LICENSES.json` lists each Cargo package compiled for OHOS, its version, license, source identifier digest and paths relative to the archive root. The inventory excludes host-only build tools.

If an archive lacks a license file, verify the exact upstream version and origin. Add the required copyright, license text or reference to the included text, and notices to Symbiosis's `Open_Source_Software_Notice.txt`. Start a new paragraph with the exact heading printed in the build error. Include non-empty `Source:` and `License:` fields in that paragraph. A heading alone is insufficient.

- For crates.io, use `Software: <name> <version> (<license>)`.
- For Git, another registry or a local crate, append ` [cargo-source-sha256=<digest>]` on that line. The lowercase hex digest hashes the UTF-8 Cargo metadata `source` including the locked Git revision, with no trailing newline. For a local crate it hashes `path+` followed by the crate directory relative to the Rust snapshot, for example `path+crates/example`. Use credential-free source identifiers. This digest identifies the origin, not the file contents.
- Only the local Apache-2.0 `openjiuwen-py` crate at `crates/ffi/py` automatically uses the Rust root LICENSE. A missing declaration or unmatched supplement stops the build.

### Check the archive before sharing it

Build the archive and verify the generated files on the host.

```bash
rustup target add aarch64-unknown-linux-ohos
bash scripts/build_ohos_core_bundle.sh ../agent-core-rust
out=outputs/rust-agent-core/board
(
    set -eu
    cd "$out"
    sha256sum -c core-ohos.tar.gz.sha256
    review=$(mktemp -d ./review-XXXXXXXX)
    tar -xzf core-ohos.tar.gz -C "$review"
    cd "$review"
    sha256sum --quiet -c SHA256SUMS
    for file in sym/{LICENSE,Open_Source_Software_Notice.txt} \
                rust/{LICENSE,Open_Source_Software_Notice.txt,CARGO-LICENSES.json} python/WHEELS.json
    do
        test -s "$file"
    done
    pwd
)
```

Before providing `core-ohos.tar.gz` to users or partners, review the directory printed above. Check that every listed license and notice is present, nonempty and covers the exact component. Wheel paths start under `python/`. Inspect the contents for local configuration or credentials. Keep both LICENSE files, both notices, the inventories and their referenced files in the archive. Share the archive checksum alongside it. Automated checks establish file integrity only. Resolve any outstanding distribution conditions before delivery.

### Deploy to a board

```bash
hdc list targets -v
export TARGET='replace-with-board-serial'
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
