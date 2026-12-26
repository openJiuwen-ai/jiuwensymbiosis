# JiuwenSymbiosis 文档中心

JiuwenSymbiosis 是基于 `openjiuwen` 的具身智能体框架。本页是文档体系的入口：说明文档在哪、怎么分类、
覆盖什么范围，以及仓库里还有哪些文档不在本目录下。**中文为权威源，英文跟随同一路径**。

## 中文文档

[**中文文档索引（docs/zh/README.md）**](zh/README.md) — 中文为权威源，全部页面按 Diátaxis 四类登记。

## English Documentation

[**English documentation index (docs/en/README.md)**](en/README.md) — every page mirrors the Chinese path.

## 覆盖范围

| 在 `docs/` 里 | 不在 `docs/` 里 |
|---|---|
| 已实现功能的使用、接入与查询文档 | 未实现的目标设计（见 [`design/`](../design/README.md)） |
| 契约、参数、默认值与错误码 | 可执行示例与演示脚本（见 [`examples/`](../examples/README.md)） |
| 与代码同步维护的操作步骤 | 子系统内的开发说明（见下节"仓内其他文档"） |

`docs/` 不承载设计草稿，也不承载临时验证记录：设计稿放 [`design/`](../design/README.md)，
一次性产物放被 Git 忽略的 `artifacts/<topic>/`。

## 文档分类

文档按 [Diátaxis](https://diataxis.fr/) 分成四类，`docs/zh/` 与 `docs/en/` 下的目录名就是类别名。
一篇文档只属于一类；跨类内容拆成多篇并互相链接。

| 类别 | 回答什么问题 | 读者姿态 |
|---|---|---|
| [Tutorial（教程）](zh/tutorial/01-quick-start.md) | "我第一次上手怎么做？" | 跟着做，有确定的成功终点 |
| [How-to（操作指南）](zh/how-to/README.md) | "我要完成某件具体的事怎么做？" | 带着目标查步骤 |
| [Reference（参考）](zh/reference/README.md) | "这个字段、参数、能力是什么意思？" | 查表，不求顺序阅读 |
| [Explanation（解释）](zh/explanation/architecture.md) | "为什么这样设计？" | 理解取舍与机制 |

某一类文档超过十篇时，该类目录下会有 `README.md` 作为栏目导读。

## 仓内其他文档

这些文档随代码走，但不在 `docs/` 下；新增页面时按它们的用途判断归属，不要重复维护同一份内容。

| 位置 | 内容 |
|---|---|
| [`design/`](../design/README.md) | 设计记录：已实现设计与目标设计，含状态与取舍 |
| [`examples/`](../examples/README.md) | 可运行示例与任务运行器说明（含无硬件 `--mock` 冒烟验证） |
| [`jiuwensymbiosis/skills/`](../jiuwensymbiosis/skills) | 内置技能库：[visual_pick](../jiuwensymbiosis/skills/visual_pick/SKILL.md)、[visual_place](../jiuwensymbiosis/skills/visual_place/SKILL.md)、[transport](../jiuwensymbiosis/skills/transport/SKILL.md) 的 `SKILL.md` |
| [`configs/simulators/`](../configs/simulators/README.md) | 仿真配置与资产约定（[English](../configs/simulators/README.en.md)） |
| [`scripts/new_adapter/`](../scripts/new_adapter/README.md) | 适配器骨架生成脚本说明 |
| [`jiuwensymbiosis_gui/workbench/assets/`](../jiuwensymbiosis_gui/workbench/assets/README.md) | 工作台静态资源与图标约定 |
| [`deploy/inference/`](../deploy/inference/README.md) | 推理服务部署清单 |

## 文档维护约定

1. **中文权威、英文跟随**：先改中文，再在同路径补英文；英文缺失由 `make docs-check` 报错。
2. **分类不混装**：操作步骤进 how-to，字段与默认值进 reference，原理进 explanation；一个页面只服务一个目标。
3. **命名与体量**：文件名 kebab-case、最多四个词；tutorial 用 `01-` 两位编号；单页正文标题不超过 20 个，超了就拆页。
4. **导航同步**：新增、改名、删除页面时，同一次提交内更新 `docs/zh/README.md`、`docs/en/README.md` 和对应类别导读。
5. **文档随 PR**：功能改动必须带文档更新；README 与 `pyproject.toml` 的版本区间、依赖描述保持一致。

## 自动化校验

`scripts/check_docs.py` 使用项目支持的 Python 3.11–3.13。`make docs-check` 默认使用
`jiuwensymbiosis` conda 环境。使用独立解释器时运行 `make docs-check CONDA_ENV= PYTHON=python3.12`。
启用 GitCode Actions 后，`.gitcode/workflows/docs.yml` 优先使用 Python 3.12，也可使用 3.11 或 3.13。
它从公开的目标仓拉取 `refs/merge-requests/<编号>/head` 和目标分支，按事件中的提交检查 PR；
推送到 `main` 时检查对应提交。在 Actions 中手动运行 `docs-check` 可校验所选分支或标签的文档，
手动运行不检查 PR 标题或变更范围。若事件提交已不可达，检查会失败，避免误检其他版本。
私有镜像需要另行配置只读检出权限。

| 规则 | 检查内容 |
|---|---|
| `readme-sections` | 根 `README.md` / `README.zh.md` 七段齐全且顺序正确，核心特性 3-5 条 |
| `bilingual-parity` | `docs/zh` 与 `docs/en` 页面路径一一对应 |
| `nav-coverage` | 每个页面登记在所属语言的索引里，且挂在正确的类别标题下 |
| `category-index` | 某类文档超过十篇时必须有该类 `README.md` 导读 |
| `naming` | kebab-case、最多四词、tutorial 编号前缀 |
| `heading-budget` | 单页正文标题不超过 20 个 |
| `links` | 仓内相对链接有效；锚点缺失仅告警 |
| `feature-docs` | 功能或公开接口变更须在同一个 PR 中更新用户文档 |
| `version-consistency` | README 与 `pyproject.toml` 的 `openjiuwen` 版本区间一致 |

在 PR 分支上运行 `python3.12 scripts/check_docs.py --pr-base main` 可复现差异检查。比较范围从与目标分支的共同祖先到当前已提交的 HEAD。需要同时检查 PR 标题时，可追加 `--pr-title "标题"`。

功能 PR 按仓库的 `feat:`、`feat(scope):` 提交或 PR 标题识别，也接受带 `!` 的写法。修改共享 API、CLI、环境契约、适配器的 API / Env / 配置、Agent 配置或 `configs/` 下的 YAML / JSON 也会触发检查。PR 须同步修改根目录的中英文 README 之一，或 `docs/`、`examples/` 中的 Markdown。评审时仍需核对内容是否覆盖实际行为变化。

规则口径源自 openJiuwen 组织规范
[《各仓资料体系治理规范》](https://gitcode.com/openJiuwen/community/blob/main/contribute/%E5%90%84%E4%BB%93%E8%B5%84%E6%96%99%E4%BD%93%E7%B3%BB%E6%B2%BB%E7%90%86%E8%A7%84%E8%8C%83.md)。
