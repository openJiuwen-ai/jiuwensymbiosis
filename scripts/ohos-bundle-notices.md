# OHOS 离线包的许可与交付检查

完整的 `core-ohos.tar.gz` 计划提供给外部用户或合作方。维护者应在每次交付前核对实际生成的压缩包。

## 核对来源

- [打包脚本](build_ohos_core_bundle.sh)在 Linux 上为 OpenHarmony ARM64、CPython 3.12 构建扩展。`OHOS_NDK` 指向 SDK 的 `openharmony/native` 目录。扩展使用 `panic=abort`，原生 panic 会终止进程。
- `symbiosis-head` 和 `rust-head` 记录提交号。Rust 快照包含打包范围内的未提交源码、`LICENSE` 和 `Open_Source_Software_Notice.txt`。脚本从快照根目录按 `LC_ALL=C` 排序普通文件的相对路径，逐文件生成 `sha256sum` 清单，再对清单求 SHA-256，写入 `rust-source.sha256`。核对[仓库声明](../Open_Source_Software_Notice.txt)中 `openjiuwen-py` 的测试版本和快照摘要时，使用同一份构建输入。
- `rust/CARGO-LICENSES.json` 记录编译到 OHOS 目标的 Cargo 包，`files` 路径相对解包根目录。`python/WHEELS.json` 记录实际打包的 wheel 版本，`licenses` 路径相对 `python/`。

## 处理缺失的许可文件

若[清单脚本](ohos_bundle.py)报告 `Missing license`，先核实该来源和版本的上游许可。在 Symbiosis 的 [Open_Source_Software_Notice.txt](../Open_Source_Software_Notice.txt) 中另起一段，首行照抄报错中的完整标题。段内写明版权、非空的 `Source:` 和 `License:`，附许可全文或指向随包全文的引用，并保留上游要求的声明。补齐后重新打包。

- crates.io 的标题为 `Software: <name> <version> (<license>)`。
- Git、自定义 registry 和本地路径包在标题同一行追加 ` [cargo-source-sha256=<digest>]`。该值与清单的 `source_sha256` 相同。对 Cargo 元数据中的完整 `source`（含 Git 锁定提交）按 UTF-8 编码、不加换行，计算 SHA-256 并取小写十六进制。对本地包使用 `path+` 加相对 Rust 快照根目录的包目录，例如 `path+crates/core`。这个摘要只标识来源。
- 仅本地 `path+crates/ffi/py` 下声明 `Apache-2.0` 的 `openjiuwen-py` 可自动引用 `rust/LICENSE`。缺少 Cargo 许可声明、声明的文件不存在或文件为空时，应修复源包。

## 交付前复核

在仓库根目录用 Bash 校验本次构建的压缩包和包内文件。

```bash
(
    set -eu
    cd outputs/rust-agent-core/board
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

自动检查只验证文件完整性和关键文件非空。打开命令输出的目录，逐项核对两份清单的引用文件、版权和许可正文是否覆盖实际版本，确认适用的分发条件，并排除本地配置、凭据和构建机私有路径。交付时保留两份 LICENSE、两份第三方声明、清单及其引用文件，随附 `core-ohos.tar.gz.sha256`。
