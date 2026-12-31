# JiuwenSymbiosis 贡献指南

本文档面向新加入仓库的开发者，覆盖：Git/GitCode 协作流程、开发行为规则、提交前的格式化 / 扫描 / 测试 / 文档更新。

> 本指南说明日常开发流程。跨工具共享的开发约束见 [AGENTS.md](AGENTS.md)，Python 和工具链配置以 [pyproject.toml](pyproject.toml) 为准。

---

## 一、环境准备

### 1.1 Python 环境

```bash
# 编辑式安装（extras 可组合，如 ".[dev,gui]"）
pip install -e ".[dev]"                                          # 核心 + 测试依赖
pip install -e ".[full]" --extra-index-url https://download.pytorch.org/whl/cu130  # + 视觉/GPU 依赖
pip install -e ".[dev,instruments]"                              # 独立仪器测试和可选通信依赖
pip install -e ".[gui]"                                          # + 现有工作台（NiceGUI，浏览器模式）
pip install -e ".[piper]"                                        # + piper 硬件 SDK
pip install -e ".[reach]"                                        # + pinocchio：URDF 可达性判据（Piper 的 urdf_path）
pip install -e ".[so101]"                                        # + SO-101 硬件依赖
pip install -e ".[cruzr]"                                        # + Cruzr（ROS 2 / 运动学）依赖
```

- Python 3.11+（`pyproject.toml` 限定 `requires-python = ">=3.11,<3.14"`）。
- 默认使用 conda 环境 `jiuwensymbiosis`（Makefile 默认走 `conda run -n jiuwensymbiosis`）。
- 工具链：`ruff`（唯一格式化 + lint 工具，Black 兼容）、`mypy`（类型检查，结果为建议性、不阻断）、`pytest`。
- 新 GUI 按独立插件安装；`.[gui]` 只安装现有工作台的 NiceGUI 依赖。接入流程见[接入 GUI 插件](docs/zh/how-to/add-gui.md)。

[独立仪器](docs/zh/reference/instruments.md)使用 `python -m jiuwensymbiosis.instruments`。安装 `.[dev,instruments]` 后，运行 `python -m pytest tests/unit_tests/instruments`。

### 1.2 关键依赖与代理清理

`clear_proxy_env()`（`jiuwensymbiosis/utils/proxy.py`，由 `jiuwensymbiosis.utils` / `jiuwensymbiosis` 导出）**必须在 `import openjiuwen` 之前调用**。HTTP 代理环境变量会导致 `httpx` 依赖 `socksio`，并把 localhost 流量绕到代理，破坏本地 vLLM / 检测调用。自写入口脚本时需自行调用。

Core 和工作台测试分别由 `tests/unit_tests/conftest.py` 和 `tests/gui/workbench/conftest.py` 自动清理代理。
根目录的 `tests/conftest.py` 保持共享 fixture 惰性加载，让 GUI 启动器测试无需导入 Core。

---

## 二、GitCode 协作流程（Fork & PR）

仓库地址：
- 主仓（upstream）：`git@gitcode.com:openJiuwen/jiuwensymbiosis.git`
- 个人 Fork（origin）：`git@gitcode.com:<你的用户名>/jiuwensymbiosis.git`

### 2.1 生成并配置 SSH Key

GitCode 使用 SSH 推送，需先在本地生成密钥并添加到 GitCode 账户。

```bash
# 1. 生成 ed25519 密钥（推荐；用真实邮箱替换）
ssh-keygen -t ed25519 -C "your_email@example.com"

# 一路回车，默认生成：
#   ~/.ssh/id_ed25519      （私钥，勿外传）
#   ~/.ssh/id_ed25519.pub  （公钥，贴到 GitCode）

# 2. 启动 ssh-agent 并加载私钥
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519

# 3. 复制公钥内容
cat ~/.ssh/id_ed25519.pub
```

登录 GitCode → **设置 → SSH 密钥 → 添加 SSH 密钥**，粘贴公钥。

```bash
# 4. 验证连通性（看到 "Welcome to GitCode, <用户名>!" 即成功）
ssh -T git@gitcode.com
```

### 2.2 Fork 主仓

登录 GitCode，打开 `openJiuwen/jiuwensymbiosis` 主仓页面 → 右上角 **Fork** → 选择自己的命名空间 → 生成 `<你的用户名>/jiuwensymbiosis`。

### 2.3 Clone 个人 Fork（origin）

```bash
# clone 你自己的 fork，默认远程名为 origin
git clone git@gitcode.com:<你的用户名>/jiuwensymbiosis.git
cd jiuwensymbiosis
```

### 2.4 设置主仓为 upstream 远程

```bash
# 添加主仓为 upstream（仅 fetch，不直接 push）
git remote add upstream git@gitcode.com:openJiuwen/jiuwensymbiosis.git

# 确认远程配置
git remote -v
# origin    git@gitcode.com:<你>/jiuwensymbiosis.git (fetch)
# origin    git@gitcode.com:<你>/jiuwensymbiosis.git (push)
# upstream  git@gitcode.com:openJiuwen/jiuwensymbiosis.git (fetch)
# upstream  git@gitcode.com:openJiuwen/jiuwensymbiosis.git (push)
```

> 约定：**只向 `origin` 推送，从不直接 push 到 `upstream`**。贡献通过 PR 回流。

### 2.5 从主仓同步代码（fetch + rebase）

```bash
# 1. 抓取 upstream 最新引用（不改动工作区）
git fetch upstream

# 2. 切到本地主分支并同步
git checkout main
git rebase upstream/main      # 把本地提交 rebase 到 upstream 最新之上
#   或用 merge：git merge upstream/main

# 3. 把同步后的 main 推到自己的 fork
git push origin main

# 4. 回到功能分支，把主仓更新 rebase 进来（避免后续 PR 落后）
git checkout <feature-branch>
git rebase main
```

**rebase 冲突处理**：

```bash
# 冲突时 Git 会暂停并标记冲突文件
# 1. 手动编辑冲突文件，解决 <<<<<<< / ======= / >>>>>>> 标记
# 2. 标记已解决
git add <已解决的文件>
# 3. 继续 rebase
git rebase --continue
#    跳过当前提交：git rebase --skip
#    放弃 rebase：git rebase --abort
```

> ⚠️ 已推送到 `origin` 并被他人拉取的分支慎用 `rebase`（会改写历史）。功能分支尚属个人开发期时 rebase 安全；公开分支优先用 `merge`。

### 2.6 提交与发起 PR

```bash
# 功能分支开发
git checkout -b feat/<short-description>
# ... 编码 + 提交前检查（见第六节）...
git add <files>
git commit -m "<type>: <subject>"   # type: feat/fix/refactor/docs/test/chore
git push origin feat/<short-description>
```

随后在 GitCode 上发起 **`origin/feat/<...>` → `upstream/main`** 的 Pull Request。约定 commit 前缀建议：`feat` 新功能、`fix` 修复、`refactor` 重构、`docs` 文档、`test` 测试、`chore` 杂项。

---

## 三、开发原则

本项目的开发约定以 [development-principles.md](.claude/rules/development-principles.md) 为准，适用于所有文件。
它覆盖需求与证据、设计投入、职责复用、改动范围和验证结果；此处引用原文件，避免维护另一份摘录。

---

## 四、代码风格规则（摘自 `.claude/rules/code-style.md`）

作用范围：`jiuwensymbiosis/**/*.py`。

- Python 3.11+，行宽 **120**（与 `pyproject.toml` 的 `[tool.ruff] line-length` 一致）。
- `ruff` 是 lint 与 format 的**唯一**工具（Black 兼容，无需单独装 `black`）。lint：`ruff check .`；格式化：`ruff format .`；自动修复：`ruff check --fix .`。
- 新公共 API 加类型注解；docstring 与同模块风格对齐。
- **禁用 `print()`**：库代码用 `get_logger(name)`（`jiuwensymbiosis.utils.logging`），统一走 `configure_logging`，确保 `TraceLogHandler` 与文件 handler 正确挂载。遗留 `logging.getLogger(__name__)` 仍合法，新代码优先 `get_logger`。
- 异步安全：库代码保持 async-safe；阻塞 I/O 在异步路径中慎用。本仓库多为同步（硬件 I/O 天然阻塞），不要无理由给 adapter/driver 撒 `async`。
- 命名遵循 PEP 8；capability 字符串用点号 `"<域>.<动词>"`（如 `motion.cartesian`、`grasp.suction`、`vision.detection`）；Config 类型 `<Feature>Config`，env 子类 `BaseRobotEnv`，api 子类 `BaseRobotApi`，driver 子类 `RobotDriver`。
- 导入用绝对导入；禁 wildcard import；分组 stdlib / 三方 / 本地；`clear_proxy_env()` 必须在 `import openjiuwen` 前调用。
- 一模块一公共类优先；私有细节以 `_` / `__` 起名；`__init__.py` 仅导出公共面、保持精简。

---

## 五、安全规则（摘自 `.claude/rules/security.md`）

作用范围：`jiuwensymbiosis/**/*.py`、`configs/**/*.yaml`。本仓库无 agent-core 那类沙箱/注入面，安全重点在**凭据、物理安全、依赖审查、代理清理**。

- **凭据**：永不在源码 / YAML 硬编码 API key、token、真实硬件端点；凭据一律来自环境变量或运行时配置。离线测试可使用 `build_mock_model()`（`jiuwensymbiosis/agent/mock_model.py`）和 `MockArmEnv`（`jiuwensymbiosis/env/mock.py`）。
- **物理安全（最重要）**：
  - 永不绕过 `SafetyRail`：Z 下限 `z_min_safe`、XY 工作空间边界、关节软限位 `joint_limits` 分别在 `goto_xyzr` / `goto_pose` / `move_joint` 前运行，禁止直接调驱动运动方法跳过 rail。
  - `z_min_safe` 是硬下限，env 子类须如实反映真实机械臂碰撞极限，**不得**为"让测试过"而设宽松值。`joint_limits` 同理：限位值以官方手册为准，未配置 `joint_limits`（`env.joint_limits is None`）时 SafetyRail 跳过越限检查但保留 q 缺失/类型/finite 检查；映射中缺键的关节同样不做越限检查（URDF 派生的映射只含声明了 `<limit>` 的关节）——**不要**为"让测试过"而硬编码未核实的宽限位。
  - 保留 `RecoveryRail` 的恢复条件，禁止吞掉异常。运动失败时保留已确认的持物。取消、`stop_confirmation="unknown"` 或环境、驱动锁存 `_stop_unconfirmed` 时，两种执行模式均禁止自动释放和回零。
  - 速度 / 力限放驱动层（`lowlevel.py`）在硬件边界强制，而非 Python 层"尽力而为"。
- **`.env` 与代理**：`.env` / `.env.*` 不得提交（已 gitignore）；`clear_proxy_env()` 必须在 `import openjiuwen` 前调用。
- **依赖审查**：新增依赖前评审 `pyproject.toml` 与安全影响；新网络面依赖需评审；合并前跑 `pip-audit`。
- **高敏区**：`jiuwensymbiosis/rails/`、`adapters/*/lowlevel.py`、`serving/` 的改动需额外评审与测试。提交前完整清单见 `skills/security-review`。

---

## 六、测试规则（摘自 `.claude/rules/testing.md`）

作用范围：`tests/**/*.py`。

- 单测路径镜像源码：`jiuwensymbiosis/tools/builder.py` → `tests/unit_tests/tools/test_builder.py`。
- `tests/unit_tests/`：核心层快、确定性、无硬件/GPU、无 GUI 依赖，运行 `make test-core`；`tests/gui/`：GUI 启动器、插件和界面套件，运行 `make test-gui`；`tests/integration/`：需真硬件/GPU/外部服务，CI 常跳过；`tests/mocks/__init__.py` 导出 API、双臂和检测器替身，合成场景见 `tests/mocks/mock_scene.py`。
- 选型：碰 serial/CAN/socket / 真相机 / 检测子进程 → integration；单函数 / 组件（`perception/scene3d.py`、`motion/approach.py`）/ rail 隔离 → unit（用 `jiuwensymbiosis.env.mock.MockArmEnv` / `MockApi`）；改 capability gating 或 tool emission → 在 `tests/unit_tests/api/` 与 `tests/unit_tests/tools/` 补测。
- `pytest` + `asyncio_mode = "auto"`（无需 `@pytest.mark.asyncio` 模板）；`pytest-mock` 可用，优先 `mocker` fixture；测试类命名 `Test<Feature>`。
- 凭据：库代码无真实凭据面，保持如此；测试 LLM 用离线 mock 模型（`build_mock_model()`，来自 `jiuwensymbiosis.agent.mock_model`），通过 `RobotAgentConfig(model=build_mock_model(), execution={"mode": "stepagent"})` 传入 `build_robot_agent`，禁硬编码真实硬件端点。
- 新公共 API（新 `ActionSpec` / `@implements` 绑定 / env 属性）需对应测试更新；用户可见行为变更需同步更新 `examples/` 与 `docs/`。

运行（用 Makefile 目标，默认走 conda 环境 `jiuwensymbiosis`）：

```bash
make test-core   # pytest tests/unit_tests/（核心层，不要求 GUI 依赖）
make test-gui    # pytest tests/gui/（工作台套件要求 .[gui]）
make test        # 默认核心测试，仅需 .[dev]
make test-all    # 全量 pytest（含 GUI 和 integration，需准备对应依赖及环境）

# Makefile 不提供单文件 / 过滤测试的便捷目标，直接用底层 pytest：
pytest tests/unit_tests/tools/test_builder.py  # 单文件
pytest -k "test_capabilities"                            # 按名过滤

# adapter 相关（脚本，非 make 目标）
python scripts/smoke_test_adapter.py --module jiuwensymbiosis.adapters.piper  # adapter 运行时冒烟
python scripts/validate_adapter.py --module jiuwensymbiosis.adapters.<name>   # adapter 静态检查
```

CI 建议拆成独立任务。核心任务无需安装 GUI；GUI 任务安装自己的可选依赖，
实际执行页面和组件测试。修改 GUI、共享 Runtime 或依赖配置时应同时验证 GUI 任务。

```bash
# 核心任务（在 CI 提供的 Python / venv 中运行，不依赖本地 conda 环境）
python -m pip install -e ".[dev]"
make test CONDA_ENV=

# GUI 任务（独立环境）
python -m pip install -e ".[dev,gui]"
make test-gui CONDA_ENV=
```

`dev` 包含使用模型替身的 HTTP 服务契约测试所需的 FastAPI / Uvicorn，
不需要 NiceGUI、Torch 或模型权重。默认测试范围由 Makefile 明确选择，
不会随 GUI 是否安装而改变，也不会将缺少 GUI 依赖当作 GUI 测试通过。
同时验证两套无硬件测试时，安装 `.[dev,gui]` 后运行 `make test test-gui`。
裸 `pytest` 与 `make test-all` 仍会收集 GUI 和集成测试，不适用于仅装 `dev` 的核心 CI。

### 双 Core 共享行为测试

修改两个 Core 共用的行为时，按[切换 Core 后端](docs/zh/how-to/switch-agent-core.md)准备好 Python Core 和 Rust Core。
后端在导入时确定，因此每个后端都要在独立进程中运行同一组测试。

```bash
(
    set -e
    for backend in python rust; do
        SYMBIOSIS_CORE_BACKEND="$backend" python -m pytest -q \
            tests/unit_tests/agent/test_core_behavior_contracts.py \
            tests/unit_tests/agent/test_abstractions.py \
            tests/unit_tests/scripts/test_mock_piper_motion.py
    done
)
```

---

## 七、提交前检查清单

全部用 Makefile 目标，按顺序执行，**全绿后再 `git commit`**。Makefile 默认走 conda 环境 `jiuwensymbiosis`（`make help` 查全部目标）。

可用目标（见 `Makefile`）：

| 目标 | 作用 |
|---|---|
| `make fix` | `ruff format` + `ruff check --fix`（自动修复格式与可修 lint） |
| `make format` | `ruff format --check`（仅检查格式，不改文件） |
| `make lint` | `ruff check --show-fixes`（仅 lint，提示可修项） |
| `make type-check` | `mypy`（仅类型检查，advisory，不阻断） |
| `make check` | `ruff format --check` + `ruff check` + `mypy` 一键自检（mypy advisory） |
| `make test-core` | `pytest tests/unit_tests/`（核心层，不要求 GUI 依赖） |
| `make test-gui` | `pytest tests/gui/`（工作台测试需 `.[gui]`） |
| `make test` | 默认核心套件，仅需 `.[dev]`，等价于 `make test-core` |
| `make test-all` | 全量 `pytest`（含 GUI 和 integration，需准备对应依赖及环境） |

```bash
# 0. 暂存待提交文件（Makefile 默认检查 staged .py；无暂存改动会报错并提示）
git add <files>

# 1. 自动修复：格式化 + 可修复 lint（会改文件，需重新暂存）
make fix

# 2. 一键自检：format check + lint + mypy（mypy 仅建议性，不阻断）
make check

# 3. 核心单元测试（仅需 .[dev]）
make test
# 涉及 GUI 时，安装 .[dev,gui] 并额外运行 make test-gui

# 4.（按需）全量测试（含 GUI 和 integration，需准备对应依赖及环境）
make test-all

# 5.（按需）adapter 改动 → 脚本冒烟（非 make 目标）
python scripts/validate_adapter.py --module jiuwensymbiosis.adapters.<name>
python scripts/smoke_test_adapter.py --module jiuwensymbiosis.adapters.piper
python examples/run_task.py --config configs/robots/piper/piper.yaml --mock \
  --max-iter 1 --no-visual-feedback --workspace /tmp/jiuwensymbiosis-smoke \
  --query "把黑色盒子放到白色盒子上面"  # Agent 接线冒烟（--mock 仅 piper：MockArmEnv + 离线模型）

# 6.（新增依赖时）依赖审计
pip-audit

# 全绿后提交（fix 改过文件，重新暂存）
git add <files>
git commit -m "<type>: <subject>"
git push origin <branch>
```

> `make` 的检查目标默认检查**已暂存的 .py 和 .pyi 文件**（`--diff-filter=ACMR`）。没有符合条件的文件时，Make 会提示 `NOTE: no staged .py changes` 并返回非零退出码。先 `git add` 再跑，或用 `COMMITS=N` 检查最近 N 个提交。
>
> Ruff 检查失败时，`make format`、`make lint` 和 `make check` 都会中止后续步骤并返回非零退出码。只有 `make type-check` 和 `make check` 中的 mypy 报错不会阻断检查。即使 Make 成功，也要查看 mypy 输出。

检查范围与环境的灵活性：

| 场景 | 命令 |
|---|---|
| 检查已暂存文件（默认） | `make check` |
| 检查最近 N 个提交的改动 | `make check COMMITS=1` |
| 用 conda 环境（默认） | `make check CONDA_ENV=jiuwensymbiosis` |
| 用 PATH 工具（不走 conda） | `make check CONDA_ENV=` |
| 只看格式是否合规 | `make format` |
| 只跑 lint | `make lint` |
| 只跑类型检查 | `make type-check` |

### 7.1 文档更新

提交前自检：是否需要同步文档？

- **用户可见行为变更**（动作、能力、CLI、配置等）同步更新相关测试和 `examples/`。先更新 `docs/zh/`，再同步 `docs/en/` 下的同路径页面。新增、改名或删除页面时，在同一提交中更新双语索引与对应类别导读。
- 配置示例沿用 [configs/README.md](configs/README.md) 的 `configs/robots/<body>/` 布局。标定产物放在 YAML 同级的 `calibration/` 目录，复验后在本地 YAML 中显式选用，保留随仓基线。
- 运行 `python scripts/check_docs.py` 验证文档。提交后可加 `--pr-base upstream/main` 检查 PR 相对主干的文档覆盖。
- **新增 adapter** 时，同步更新中英文的 `tutorial/02-build-first-adapter.md` 及相关 How-to 和 Reference。
- 仅当全局不变量、通用开发流程或任务路由入口变化时更新 `AGENTS.md`。仅当 Claude 专属工作流变化时更新 `CLAUDE.md`。
- **新安全/物理安全相关** → 复核 `.claude/rules/security.md` 与 `skills/security-review` 是否需要补充。
- 深参考手册从 [`docs/README.md`](docs/README.md) 进入，按 Tutorial、How-to、Reference、Explanation 分类查读。

---

## 八、Skills 速查（按需调用）

`.claude/skills/` 是按需加载的深度参考，不要每次编辑都翻；遇到对应模式时再查：

| Skill | 何时用 |
|---|---|
| `module-design` | 在实现前梳理公共契约、模块职责、生命周期和跨模块变更 |
| `gitcode-pr-review` | 检视 GitCode 合并请求，核对变更和测试证据 |
| `python-testing` | 深度 pytest：TDD、fixtures、factory fixtures、mocking、async、adapter 冒烟 |
| `security-review` | PR 前清单：secrets、物理安全、subprocess、依赖、log/trace 卫生 |
| `review-architecture-change` | 从架构视角审查改动：职责漂移、层次侵入、重复抽象、概念分裂 |

---

## 九、一页速查

```bash
# === 日常循环 ===
git checkout -b feat/xxx
# ...编码...
git add <files>                    # make 默认检查 staged .py，先暂存
make fix                           # ruff format + ruff check --fix（改文件后重新暂存）
git add <files>
make check                         # format check + lint + mypy(advisory)
make test-core                     # 核心层，不要求 GUI 依赖
make test-gui                      # GUI 测试；工作台套件需安装 .[gui]
make test                          # 默认核心测试，仅需 .[dev]
# ...按需更新 docs/examples...
git commit -m "feat: xxx"
git push origin feat/xxx
# 在 GitCode 发起 origin/feat/xxx → upstream/main 的 PR

# === 同步主仓 ===
git fetch upstream
git checkout main && git rebase upstream/main && git push origin main
git checkout feat/xxx && git rebase main     # 把主仓更新并进功能分支
```

| 规则 | 要点 |
|---|---|
| 行为 | 先思考、简洁、外科式、目标驱动 |
| 格式 | `ruff`（120 行宽），禁 `print()` 用 `get_logger` |
| 安全 | 不绕 `SafetyRail`，`z_min_safe` 如实，凭据走 env |
| 测试 | 核心在 `tests/unit_tests/`，GUI 在 `tests/gui/`；用 `Mock*` 保持无硬件 |
| 提交 | `make fix` → `make check` → `make test-core` / `make test-gui` → 更新文档 → commit |
