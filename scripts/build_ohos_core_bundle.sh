#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Offline comparison bundle for the RoboPi CPython 3.12 runtime. No device writes.
set -euo pipefail
cd "$(dirname "$0")/.."
core=$(realpath "${1:-../agent-core-rust}")
ndk=$(realpath "${OHOS_NDK:?Set OHOS_NDK to the OpenHarmony SDK native directory}")
out=outputs/rust-agent-core/board
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
stage="$work/bundle"
mkdir -p "$work/src" "$stage"/{sym,rust,python,home,tmp,outputs} "$out"

# Read the working tree, including new source files. Do not build in the developer's
# checkout or copy an old native module left by maturin develop.
git -C "$core" ls-files -cz --others --exclude-standard -- Cargo.toml Cargo.lock crates plugins tests scripts LICENSE |
    tar -C "$core" --null -T - -cf - | tar -C "$work/src" -xf -
(
    cd "$work/src"
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
) > "$stage/rust-source.sha256"
git -C "$core" rev-parse HEAD > "$stage/rust-head"
git rev-parse HEAD > "$stage/symbiosis-head"

(
    cd "$work/src"
    export PATH="$ndk/llvm/bin:$PATH"
    export PYO3_CROSS=1 PYO3_CROSS_PYTHON_VERSION=3.12 PYO3_PYTHON="$(command -v python)"
    export CC_aarch64_unknown_linux_ohos=aarch64-unknown-linux-ohos-clang
    export CXX_aarch64_unknown_linux_ohos=aarch64-unknown-linux-ohos-clang++
    export AR_aarch64_unknown_linux_ohos=llvm-ar
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_OHOS_LINKER=aarch64-unknown-linux-ohos-clang
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_OHOS_RUSTFLAGS="-C panic=abort"
    cargo build --locked --release --target-dir target --target aarch64-unknown-linux-ohos -p openjiuwen-py
    cp -r crates/ffi/py/python/openjiuwen_py crates/ffi/py/pyproject.toml LICENSE "$stage/rust/"
    cp target/aarch64-unknown-linux-ohos/release/libopenjiuwen_py.so \
        "$stage/rust/openjiuwen_py/_rust.cpython-312-aarch64-linux-ohos.so"
)

# The board supplies native dependencies and the venv. Overlay only the pure Python
# distributions needed for the comparison. Ignore installed scripts and caches.
python - "$stage/python" <<'PY'
import base64
import hashlib
import sys
from importlib.metadata import distribution
from pathlib import Path

for name in ("openjiuwen", "json-repair"):
    dist = distribution(name)
    if name == "openjiuwen" and dist.version != "0.1.17":
        raise SystemExit("Activate the Symbiosis environment with openjiuwen==0.1.17")
    if "Root-Is-Purelib: true" not in dist.read_text("WHEEL"):
        raise SystemExit(f"{name} must be a pure Python wheel")
    for item in dist.files:
        if item.parts[0] != name.replace("-", "_") and not item.parts[0].endswith(".dist-info"):
            continue
        if item.suffix == ".pyc" or item.name in {"direct_url.json", "INSTALLER", "REQUESTED", "RECORD"}:
            continue
        data = item.locate().read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        if ".." in item.parts or not item.hash or item.hash.mode != "sha256" or digest != item.hash.value:
            raise SystemExit(f"Cannot verify installed file {item}")
        dest = Path(sys.argv[1]) / item
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
PY

git ls-files -z -- jiuwensymbiosis jiuwensymbiosis_gui pyproject.toml LICENSE Open_Source_Software_Notice.txt \
    scripts/__init__.py scripts/calibrate scripts/spatial examples/__init__.py examples/run_task.py \
    tests/{__init__,helpers,conftest}.py tests/mocks tests/unit_tests/{__init__,conftest}.py \
    tests/unit_tests/agent/{__init__,test_core_behavior_contracts,test_abstractions}.py |
    tar --null -T - -cf - | tar -C "$stage/sym" -xf -
cp scripts/benchmark_agent_core.py "$stage/sym/scripts/"
mkdir -p "$stage/sym/tests/unit_tests/scripts"
cp tests/unit_tests/scripts/{__init__,test_mock_piper_motion}.py "$stage/sym/tests/unit_tests/scripts/"
git archive HEAD configs/piper/piper.yaml | tar -C "$stage/sym" -xf -
cat > "$stage/run.sh" <<'SH'
#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")" && pwd)
export HOME="$ROOT/home" TMPDIR="$ROOT/tmp"
export PYTHONPATH="$ROOT/sym:$ROOT/rust:$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export LD_PRELOAD=/sys_prod/robot/out/lib/libpython3.12.so.1.0${LD_PRELOAD:+:$LD_PRELOAD}
cd "$ROOT/sym"
exec /data/jiuwen/venv/bin/python "$@"
SH
(
    cd "$stage"
    find sym rust python run.sh rust-head symbiosis-head rust-source.sha256 -type f -print0 |
        LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
)
tar -C "$stage" -czf "$work/core-ohos.tar.gz" .
mv "$work/core-ohos.tar.gz" "$out/"
(cd "$out" && sha256sum core-ohos.tar.gz | tee core-ohos.tar.gz.sha256)
