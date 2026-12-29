# 独立仪器接入

> 类别：Reference。

机器人沿用原来的任务入口、配置、工具和 Runtime。仪器由单独的 `InstrumentExecutor` 执行显式动作序列，不注册到机器人 Agent，也不支持机器人和仪器混合规划。建议独立进程运行仪器服务。

## 安装和离线检查

在仓库根目录可使用已有环境执行 `python -m pip install -e ".[instruments]"`，也可选用以下 uv 流程。示例仅配置本机回环地址，检查配置不会启动服务、创建任务或连接设备。

```bash
uv venv --python 3.11
uv pip install -e '.[instruments]'
.venv/bin/python -m jiuwensymbiosis.instruments --config configs/instruments/direct.example.yaml
.venv/bin/python -m jiuwensymbiosis.instruments --config configs/instruments/mcp.example.yaml
```

每份配置只选择一种访问方式。请仅加载可信部署者提供的配置，尤其是可启动本地子进程的 stdio 配置。

- `direct` 在 installation 中声明物理设备标识、协议映射、动作契约和约束，permissions 按调用者授权。示例只有读动作，未验证真实设备。
- `mcp` 声明远端 authority、physical_device_id、传输方式及工具白名单。客户端持有委托调用锁，物理资源由远端服务管理。写工具须固定人工审阅的输入 Schema 摘要 `input_schema_sha256`。可用 `mcp.config.input_schema_digest` 计算摘要。

## 配置字段

顶层使用 `instrument`，不接受机器人 `adapter` 或 `adapters`。必填 `access` 为 `direct` 或 `mcp`，没有自动探测。

| 模式 | 字段与约束 |
| --- | --- |
| direct | 必填 `installation`，含版本、设备列表及动作定义。每台设备须有唯一 `physical_device_id`、设备 ID、型号、操作 ID、驱动和连接配置。默认未配置，写入需审核状态协议。可选 `permissions` 按主体列出完整工具名，默认空映射。 |
| mcp | 必填稳定的 `authority`、`physical_device_id`、`transport` 和非空 `tools`。超时 `timeout_s` 默认 30 秒，范围 (0, 600]。stdio 使用 `command` 和可选 `args`，streamable_http 使用 `url` 和可选 `headers_env`。 |
| mcp.tools | 每项必填唯一 `name`，`principals` 默认 [local]，`read_only` 默认 false。异步 `semantics` 同时配置 handle_field、status_field、query_tool，可选 stop_tool。默认 incomplete 为失败，blocked 和 unknown 保留阻断。 |

## 执行和证据

仅当配置已完成部署审核时，才在独立入口额外传入 `--execute steps.json --workspace DIR --request-id ID`。这会实际连接配置的设备。以下为直连示例的步骤文件格式。

```json
[{"op":"controller_c1472135__controller_read","params":{},"bind":"reading"}]
```

Python 调用方可用 `jiuwensymbiosis.instruments.api.InstrumentExecutor` 的上下文管理器，依次调用 `prepare_binding`、`submit_actions`、`wait_for_job`。结果绑定支持读取先前返回的 JSON 字段及整数偏移，例如 `reading.temperature_c + 15`。执行前预检全部步骤的动作名和权限，执行到每一步时解析绑定值、校验参数并检查设备状态。后续步骤失败不会回滚已完成的动作。

任务和动作记录位于工作区的 `instruments/jobs.sqlite3`。重复提交使用同一个请求 ID。跨任务重试同一物理动作时显式复用步骤的 `request_key`。同键不同参数会被拒绝。通过 `list_invocations(job_id)` 核对执行证据，`read_events(job_id)` 查询事件。

## 通信端点锁和异常退出

仪器在独立线程中执行，不占用机器人的进程执行槽。所有协作进程须使用同一资源目录和一致的物理设备 ID。直连任务先离线核对所有步骤的动作名和权限，再一次性申请这些步骤涉及的设备与通信端点。只连接本次任务用到的设备。任一所需资源被占用时，整个任务在连接前被拒绝，已取得的锁随即释放。未使用的设备仍可由机器人独立申请，但共用同一个通信端点的设备仍互斥。

| 资源 | 锁与范围 |
| --- | --- |
| 物理设备 | `physical:<physical_device_id>`，同一设备更换通信地址仍互斥 |
| 串口 | `serial:<规范化路径>`，与 SO-101 的串口资源键一致。指向同一端口的符号链接共用锁，同一份配置不能重复声明该串口 |
| HTTP(S) | `tcp:<主机>:<端口>`，合并本机回环地址、主机名大小写、默认端口等别名。共享同一网关端口的任务串行执行，不解析 DNS 别名 |
| MCP | 保留远端所有者和物理设备组成的委托锁。由远端负责实际端点互斥 |

准备配置时记录串口的规范化路径及设备节点身份。打开前重新检查路径，打开后在写入前比对文件描述符。Linux 使用 `O_PATH` 和 `/proc/self/fd` 固定节点，部署环境需要可访问 procfs。设备在准备时缺失、路径被重定向或节点被替换时，拒绝发送命令。请核对实际设备后重新加载配置。节点身份不能证明设备的硬件序列号。

共享目录根下使用资源键 SHA-256 对应的 `.lock` 和 `.json`。进程崩溃会释放文件锁，但遗留记录仍阻止机器人和仪器接管相同硬件。机器人全局状态可能显示 busy 或 blocked，其他资源仍可独立申请。MCP 委托记录位于 `instruments/` 子目录。升级前停用旧进程，先启动仪器执行器迁移旧硬件记录，检查冲突并核对未决任务，再启用机器人。未迁移的旧记录对机器人不可见。

物理设备的 `.authority` 在根目录绑定证据库绝对路径。迁移工作区前停止所有相关服务，核对没有未决任务和遗留租约，备份完整数据库及资源目录。由管理员在新环境保持原绝对路径（例如挂载原数据卷），校验历史请求及设备归属，再恢复服务。路径变化时拒绝接管，没有自动重绑定或清空历史的入口。不要删除锁、归属文件或仅复制空数据库。

`response` 只表示协议响应，只有经过声明的设备证据验证才可认定 `physical`。请求取消、断开连接或等待超时均不能证明物理停止。结果未知时停止后续下发并保持阻断，不自动重发。受信任的运维人员确认设备状态、清理结果和终止证据后，才能对 unknown 记录调用 `reconcile_invocation`。

取得全部文件锁后，执行器先在数据库登记 `reserving` 任务，再写入共享记录，最后持久化 `running` 才允许连接设备。异常重启时，只有确认原进程已退出、任务仍处于 `reserving`、没有调用记录、资源目录一致且残留记录的状态、属主、操作 ID 和代次均匹配，才自动清理并标记启动失败。更早版本遗留的无任务记录不能凭缺少任务推断设备空闲，需要人工核实。旧版误标为孤立的成功任务需要原始成功和清理事件、调用结果及资源状态相互印证才能恢复，不重发动作。

执行器启动时会核对未清理任务的进程。只有确认原进程已退出，才将遗留的 intent 和 pending 转为 unknown、任务标记为 blocked，保留原证据且不重发。如果动作已有终态或尚无动作记录，使用 `reconcile_cleanup` 核对清理。以上接口仅限可信运维人员在确认设备停止后调用，必须提供非空证据及已完成的 CleanupReport。PID 重用或无法核实时保留阻断。

`close(timeout=5.0)` 使用所有工作线程共享的秒数上限。超时抛出 TimeoutError，保留执行中的锁和数据库。等待工作线程结束后再次关闭，不要自行删除占用记录。

串口回执用 `response: {equals: ACK}` 声明，移除行终止符后必须整行匹配。旧字段 contains 同样按整行匹配。MCP 异步任务的查询响应必须回传与首次下发相同的任务句柄，类型也必须一致。缺失或冲突会阻断后续动作。

## MCP 导出

`examples/instruments/run_mcp_server.py --help` 列出独立 stdio 服务的参数。仅导出显式允许的直连动作。HTTP 部署使用 `jiuwensymbiosis.instruments.serving.mcp.RuntimeMCPServer.streamable_http_app(authenticate)` 并由部署者提供身份认证。

客户端通过 `_meta["symbiosis/request_key"]` 传入稳定动作键，按返回的 job_id 调用 `symbiosis_get_job`、`symbiosis_wait_job` 或 `symbiosis_request_stop`。远端动作的停止、查询、物理终止条件由部署者在 RemoteSemantics 中明确声明。

## 新仪器与测试

`direct.onboarding` 校验候选文档并输出新的 installation 文件。将内容放入 instrument.installation 后单独配置权限。回退时选回上一份已审核部署文件。通过 `direct.device_skills.export_device_skills` 导出每设备 Skill，使用 `direct.skill_verification.verify_device_skills` 核验。静态导出不打开设备。完整合成示例见 `tests/unit_tests/instruments/direct/onboarding/fixtures/temperature_fixture.py`。

```bash
# wheel 安装测试需要环境内有 pip
uv pip install -e '.[dev,instruments]' pip
.venv/bin/python -m pytest tests/unit_tests/instruments
.venv/bin/python -m pytest tests/unit_tests --ignore=tests/unit_tests/instruments
```

测试使用软件设备、伪串口和本机回环服务，不验证真机时序、物理停止或测量精度。

## 配置迁移和输出约定

旧字段 `instruments`、`instrument_permissions` 和 `instrument_mcp` 会被拒绝。直连部署将前两项分别移至 `instrument.installation` 和 `instrument.permissions`，设置 `instrument.access: direct`。远端部署将原 MCP 字段移至 `instrument`，设置 `access: mcp`。移除顶层机器人选择字段。

- 直连动作使用封闭对象参数 schema，字符串参数须声明枚举。设备配置 `configured: true` 时提供非空 `configuration_evidence`。通过 `limits` 限制数值范围和步长，`protocol` 声明写入前后的状态观测。串口使用 `serial_line`，HTTP 写入使用 POST。下发前检查 `guards`，`completion` 观测单独保留，`output_schema` 校验原始响应。禁止外部引用。完成规则为 `protocol_response_verified`。
- `RemoteSemantics` 的 `request_key_parameter` 与 `request_key_meta` 只能选择一项传递去重键。`handle_parameter` 默认是 `job_id`。可用 `success_values` 和 `failure_values` 自定义两组互不重叠的状态。
- MCP 默认成功值为 succeeded，默认失败值为 failed、cancelled、incomplete。blocked 和 unknown 保留为不确定状态。默认 `completion_scope` 为 response，physical 需要 `evidence_field` 和非空 `evidence_equals`。通过 `headers_env` 映射环境变量中的请求头。

CLI 将单行 JSON 写入标准输出，非 ASCII 字符使用 JSON 转义。诊断信息写入标准错误。写入或刷新失败会返回非零退出码。输出失败不能证明命令未执行，请按请求 ID 查询记录。

自动修复误标的历史成功任务需要配套的 `run_finished` 和 `cleanup` 事件。只有 `finished` 事件的中间版本会在证据匹配时保留成功终态，仍须受信任人员确认清理。
