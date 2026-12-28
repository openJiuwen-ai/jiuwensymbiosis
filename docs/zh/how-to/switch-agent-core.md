# 切换 Python Core 和 Rust Core

Symbiosis 默认使用 Python Core（`openjiuwen==0.1.17`）。在启动 Python 进程前设置 `SYMBIOSIS_CORE_BACKEND`。每个进程只加载一个后端，已运行的应用需要重启才能切换。

后端名称忽略大小写和首尾空白。空字符串、纯空白或其他未知取值会在导入时触发 `ValueError`。要恢复默认值，请执行 `unset SYMBIOSIS_CORE_BACKEND`。

## 切换到 Rust Core

先在当前 Python 环境中安装从 [agent-core-rust](https://gitcode.com/openJiuwen/agent-core-rust) 的 `crates/ffi/py` 构建的 `openjiuwen-py` wheel，确保它与当前 Python 版本和平台匹配。绑定缺失或不兼容时，导入会报错，Symbiosis 不会自动切回 Python Core。

```bash
export SYMBIOSIS_CORE_BACKEND=rust
python -c "from jiuwensymbiosis.agent.abstractions import CORE_BACKEND; print(CORE_BACKEND)"
```

## 切回 Python Core

```bash
export SYMBIOSIS_CORE_BACKEND=python
python -c "from jiuwensymbiosis.agent.abstractions import CORE_BACKEND; print(CORE_BACKEND)"
```

确认输出为所选的 `rust` 或 `python` 后，在同一终端启动应用。
