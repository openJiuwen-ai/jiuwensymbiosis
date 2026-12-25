# 切换和对比 Agent Core

Symbiosis 仍在 Python 进程中运行。默认后端使用 `openjiuwen==0.1.17`。设置 `SYMBIOSIS_CORE_BACKEND=rust` 后，stepagent 通过 `openjiuwen_py.single_agent.ReActAgent` 调用 Rust 扩展。模型回调、机器人动作和 Rail 仍可由 Python 实现。fastagent 有自己的规划和派发路径，不能用本页的 stepagent 数据估算它的性能。

## 主机验证

从 [agent-core-rust](https://gitcode.com/openJiuwen/agent-core-rust) 的 `crates/ffi/py` 为目标平台和 Python ABI 单独构建 `openjiuwen-py`。Symbiosis 的 `pyproject.toml` 不从包索引安装该可选绑定，因为版本号 `0.1.0` 无法唯一标识所需的 FFI 实现。

板测使用 `e1b3c911638cf2e655a4d4ea0f16258ccd228a38`。当时 `rust-source.sha256` 覆盖 1,742 个文件，摘要为 `dfb349221192c8aecccca538d84eed95c84bd2fa99b87e9723eab9485706def3`。当前脚本还把 Rust 仓的 `Open_Source_Software_Notice.txt` 纳入快照，同一份源码按新口径共 1,743 个文件，摘要为 `35d6c5108b6f3643b7fa8bfefbbfc0ef2ef7f9e149861044ce89f3cb69b46fb4`。复测时保留快照和 wheel，其他构建应先运行下方两组契约测试。

在安装了 Symbiosis 测试依赖和 maturin 的环境中，从仓库根目录执行。下面的命令将绑定安装到独立目录。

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

选择后端要在导入前完成。更换后端时启动新进程。缺少 Rust 扩展、ABI 不匹配或绑定缺少需要的接口时，请先查看异常链中的原始导入错误。运行时不会自动改用 Python Core。

## RoboPi 开发板

打包脚本面向 Linux 主机、OpenHarmony ARM64 和板载 CPython 3.12。板上需要已有 `/data/jiuwen/venv/bin/python`、`/sys_prod/robot/out/lib/libpython3.12.so.1.0` 以及 Symbiosis 和 Python Core 的第三方依赖。测试需要 pytest 和 pytest-asyncio。`openjiuwen==0.1.17` 的 wheel 元数据声明 `numpy!=2.4.0`，只排除这一版。请核对实际加载的 NumPy 版本。

在主机设置 `OHOS_NDK` 指向 SDK 的 `openharmony/native`。脚本在临时目录构建 Rust 工作树快照，包含未提交的源码。使用 release 和 `panic=abort`，原生 panic 可终止当前进程。部署包包含 Symbiosis 源码、模拟任务、两个 Core、json-repair 和文件校验清单。其余依赖由开发板提供。脚本只生成压缩包，不访问板端。

### 许可清单

`python/WHEELS.json` 记录实际 Python Core 和 json-repair 版本及许可文件。脚本校验 wheel 的 RECORD 摘要，遇到符号链接或缺失许可文件时停止打包。`rust/CARGO-LICENSES.json` 列出为 OHOS 编译的 Cargo 包名、版本、许可、来源标识摘要和相对压缩包根目录的文件路径。仅在主机运行的构建工具不计入。

若 crate 没有独立许可文件，先核对对应版本和来源的上游许可。在 Symbiosis 的 `Open_Source_Software_Notice.txt` 中补充版权信息、许可全文或随包许可全文的引用，以及必要的声明。新段落以打包报错中给出的完整标题行开头，随后在同段写明非空的 `Source:` 和 `License:` 字段。只有标题的条目不能作为许可依据。

- crates.io 包使用 `Software: <name> <version> (<license>)`。
- Git、自定义 registry 或本地路径包需在同一行追加 ` [cargo-source-sha256=<digest>]`。摘要按 Cargo 元数据中完整的 `source` 值（含 Git 锁定版本）计算，使用 UTF-8 编码、不带末尾换行，结果为小写十六进制。路径包使用 `path+` 加包目录相对 Rust 快照根的路径，例如 `path+crates/example`。请使用不含凭据的来源标识。此摘要只用于区分来源，文件内容另行校验。
- 只有位于 `crates/ffi/py` 且声明 Apache-2.0 的本地 `openjiuwen-py` 自动沿用 Rust 根 LICENSE。缺少许可声明或无法匹配补充条目时停止打包。

### 对外提供前检查压缩包

在主机构建并检查生成的文件。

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

向用户或合作方提供 `core-ohos.tar.gz` 前，检查上面输出的目录。逐项核对清单中引用的许可文件和声明存在、内容非空且覆盖对应版本。wheel 文件路径相对 `python/`。检查包内是否含有本地配置或凭据。压缩包应完整保留两份 LICENSE、两份第三方声明、清单及其引用文件，并随包提供压缩包校验和。自动检查只能核对文件完整性，对外提供前仍需确认适用的分发条件。

### 上板运行

```bash
hdc list targets -v
export TARGET='替换为开发板序列号'
dir="/data/local/tmp/jiuwen-core-$(date +%Y%m%d-%H%M%S)"
hdc -t "$TARGET" shell "umask 077 && mkdir '$dir'"
hdc -t "$TARGET" file send "$out/core-ohos.tar.gz" "$dir/core-ohos.tar.gz"
hdc -t "$TARGET" shell "cd '$dir' && sha256sum core-ohos.tar.gz"
cat "$out/core-ohos.tar.gz.sha256"
```

核对两个 SHA-256 一致后再解包。启动脚本只为子进程配置模块搜索路径、私有工作目录和板载 libpython。若系统自带的 ROS 测试插件与 pytest 不兼容，可像下面这样只加载 asyncio 插件。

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

## 核对模拟动作回执

Piper CLI 的模拟臂在 `home` 和 `goto_xyzr` 后读取模拟状态。到位时，回执包含 `ok=true`、`goal_reached=true`、`evidence="simulated"` 和 `actual_pose`。坐标或指定的偏航角不符时，`goal_reached=false`。反馈缺失时，`ok=false`、`goal_reached=null`，并通过 `skip_recovery` 阻止仅因读回失败而自动恢复。模拟状态不能证明真实机械臂已到位。

比较真实模型时，分别记录工具顺序、模型轮次、最终读数和任务墙钟时间。动作内部读回不计作模型调用 `get_pose`。若提示词要求最后读一次位姿，单独统计在此之前的额外查询。CLI 的 `--mock` 同时使用脚本模型，真实模型复测需单独给模拟会话配置模型。

## 解读结果

两个后端各用独立进程。每次任务复用已连接的模拟机械臂与脚本模型，通过 `run_robot_task` 创建和关闭 Agent。只有三轮模型请求、两次按序执行的 `goto_xyzr`、两次正确的回执和最终答复都符合预期，脚本才写出结果。保留安全检查，关闭视觉反馈和追踪。整个过程无需真实模型或机器人。

| 字段 | 口径 |
| --- | --- |
| `cold_start_ms` | 创建进程前至模拟会话就绪，保留操作系统文件缓存 |
| `first_task_ms` | 进程内第一次完整任务，单独统计 |
| `samples_ms`、`p50_ms`、`p95_ms` | 排除第一次任务和预热后各次耗时、中位数和最近秩 P95 |
| `peak_rss_kib` | 子进程截至任务结束的峰值常驻内存，含解释器、导入和初始化 |
| `rust_over_python` | Rust 测量值除以 Python 测量值，小于 1 表示耗时或内存更低 |

默认先运行 Python。重复比较时可用 `--backend python` 和 `--backend rust` 交换先后顺序，每轮另存一个 JSON。分别统计进程级中位数，并合并各自的 `samples_ms` 计算稳态分位数。通过 `symbiosis_path`、`core_path` 和 `native_extension` 确认实际加载位置。
