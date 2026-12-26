# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for scripts/check_docs.py — documentation governance checker.

Each test builds a tiny fake repository under ``tmp_path`` and points the
checker at it with ``--root``. The checker module is loaded by path so the
script does not need to become an installed package. No test touches the real
documentation tree, which is large and changes independently of the checker.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKER_PATH = REPO_ROOT / "scripts" / "check_docs.py"

OPENJIUWEN_DEPENDENCY = "openjiuwen>=1.0.0,<=1.2.0"

README_EN = f"""# Demo Project

Demo project positioning paragraph: what the project is and who it serves.

## Core Features

- feature one
- feature two
- feature three

## Related Documentation

- [Documentation index](docs/README.md)

## Requirements

| Dependency | Version |
| --- | --- |
| Core | `{OPENJIUWEN_DEPENDENCY}` |

## Installation

```bash
pip install demo
```

## Quick Start

Run the demo task.

## License

Apache-2.0
"""

README_ZH = f"""# 演示项目

演示项目的项目定位段落：项目是什么、服务谁。

## 核心特性

- 特性一
- 特性二
- 特性三

## 相关文档

- [文档索引](docs/README.md)

## 环境要求

| 依赖 | 版本 |
| --- | --- |
| 核心依赖 | `{OPENJIUWEN_DEPENDENCY}` |

## 安装指南

```bash
pip install demo
```

## 快速开始

运行演示任务。

## 许可证

Apache-2.0
"""

PYPROJECT = f"""[project]
name = "demo"
version = "0.1.0"
dependencies = [
    "{OPENJIUWEN_DEPENDENCY}",
]
"""

DOCS_INDEX = """# 文档中心

Documentation hub. Chinese is authoritative; English follows the same paths.

## 中文文档

[中文文档索引](zh/README.md)

## English Documentation

[English documentation index](en/README.md)
"""

ZH_INDEX = """# 中文文档

本文档索引按 Diátaxis 四类登记 `docs/zh` 下的页面。英文索引见 [English](../en/README.md)。

## 教程（Tutorial）

- [快速开始](tutorial/01-quick-start.md)

## 操作指南（How-to）

- [做一件事](how-to/do-thing.md)

## 参考（Reference）

- [接口](reference/api-reference.md)

## 解释（Explanation）

- [设计动机](explanation/why.md)
"""

EN_INDEX = """# English Documentation

This index lists every page under `docs/en` by Diátaxis category.

## Tutorial

- [Quick Start](tutorial/01-quick-start.md)

## How-to guides

- [Do a Thing](how-to/do-thing.md)

## Reference

- [API](reference/api-reference.md)

## Explanation

- [Why](explanation/why.md)
"""

PAGE = """# {title}

Intro sentence for {title}.

## Section one

Text.

## Section two

More text.
"""

ZH_PAGES = {
    "tutorial/01-quick-start.md": "快速开始",
    "how-to/do-thing.md": "做一件事",
    "reference/api-reference.md": "接口",
    "explanation/why.md": "设计动机",
}

EN_PAGES = {
    "tutorial/01-quick-start.md": "Quick Start",
    "how-to/do-thing.md": "Do a Thing",
    "reference/api-reference.md": "API",
    "explanation/why.md": "Why",
}


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Load scripts/check_docs.py by path and register it for dataclasses."""
    spec = importlib.util.spec_from_file_location("check_docs_under_test", CHECKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture()
def fake_repo(tmp_path: Path) -> Path:
    """Create a minimal repository tree that satisfies every checker rule."""
    _write(tmp_path / "README.md", README_EN)
    _write(tmp_path / "README.zh.md", README_ZH)
    _write(tmp_path / "pyproject.toml", PYPROJECT)
    _write(tmp_path / "docs/README.md", DOCS_INDEX)
    _write(tmp_path / "docs/zh/README.md", ZH_INDEX)
    _write(tmp_path / "docs/en/README.md", EN_INDEX)
    for relative, title in ZH_PAGES.items():
        _write(tmp_path / "docs/zh" / relative, PAGE.format(title=title))
    for relative, title in EN_PAGES.items():
        _write(tmp_path / "docs/en" / relative, PAGE.format(title=title))
    return tmp_path


def _findings(checker: ModuleType, root: Path, rule: str) -> list:
    return [finding for finding in checker.run_checks(root) if finding.rule == rule]


def test_clean_tree_exits_zero(checker: ModuleType, fake_repo: Path, capsys) -> None:
    assert checker.main(["--root", str(fake_repo)]) == 0
    assert "PASS" in capsys.readouterr().out
    errors = [finding for finding in checker.run_checks(fake_repo) if finding.severity == checker.ERROR]
    assert errors == []


def test_missing_english_counterpart_reported(checker: ModuleType, fake_repo: Path) -> None:
    (fake_repo / "docs/en/how-to/do-thing.md").unlink()

    findings = _findings(checker, fake_repo, "bilingual-parity")

    assert len(findings) == 1
    assert findings[0].severity == checker.ERROR
    assert findings[0].path == "docs/zh/how-to/do-thing.md"
    assert "docs/en/how-to/do-thing.md" in findings[0].message


def test_twenty_one_headings_reported(checker: ModuleType, fake_repo: Path) -> None:
    page = fake_repo / "docs/zh/how-to/do-thing.md"
    body = "# Do a Thing\n\n" + "".join(f"## Section {index}\n\nText.\n\n" for index in range(1, 22))
    _write(page, body)

    findings = _findings(checker, fake_repo, "heading-budget")

    assert len(findings) == 1
    assert findings[0].severity == checker.ERROR
    assert findings[0].path == "docs/zh/how-to/do-thing.md"
    assert "21 headings" in findings[0].message


def test_broken_relative_link_reported(checker: ModuleType, fake_repo: Path) -> None:
    page = fake_repo / "docs/zh/how-to/do-thing.md"
    _write(page, page.read_text(encoding="utf-8") + "\n[Missing page](missing-page.md)\n")

    findings = [finding for finding in _findings(checker, fake_repo, "links") if finding.severity == checker.ERROR]

    assert len(findings) == 1
    assert findings[0].path == "docs/zh/how-to/do-thing.md"
    assert "missing-page.md" in findings[0].message


def test_fenced_headings_ignored_by_budget(checker: ModuleType, fake_repo: Path) -> None:
    page = fake_repo / "docs/en/how-to/do-thing.md"
    real = ["# Do a Thing", ""] + [f"## Real {index}\n\nText.\n" for index in range(1, 20)]
    fenced = ["```markdown", "## Fake one", "## Fake two", "## Fake three", "## Fake four", "## Fake five", "```"]
    _write(page, "\n".join(real + fenced) + "\n")

    assert _findings(checker, fake_repo, "heading-budget") == []


def test_unresolved_anchor_is_warning_only(checker: ModuleType, fake_repo: Path) -> None:
    page = fake_repo / "docs/zh/how-to/do-thing.md"
    _write(page, page.read_text(encoding="utf-8") + "\n[Broken anchor](#no-such-heading)\n")

    warnings = [finding for finding in _findings(checker, fake_repo, "links") if finding.severity == checker.WARNING]

    assert len(warnings) == 1
    assert "#no-such-heading" in warnings[0].message
    assert checker.main(["--root", str(fake_repo)]) == 0


def test_missing_language_index_reported(checker: ModuleType, fake_repo: Path) -> None:
    (fake_repo / "docs/zh/README.md").unlink()

    findings = _findings(checker, fake_repo, "nav-coverage")

    assert any("missing zh documentation index" in finding.message for finding in findings)
    assert checker.main(["--root", str(fake_repo)]) == 1


def test_page_missing_from_language_index_reported(checker: ModuleType, fake_repo: Path) -> None:
    index = fake_repo / "docs/zh/README.md"
    text = index.read_text(encoding="utf-8").replace("- [做一件事](how-to/do-thing.md)\n", "")
    _write(index, text)

    findings = _findings(checker, fake_repo, "nav-coverage")

    assert len(findings) == 1
    assert findings[0].path == "docs/zh/how-to/do-thing.md"
    assert "docs/zh/README.md" in findings[0].message


def test_page_listed_under_wrong_category_reported(checker: ModuleType, fake_repo: Path) -> None:
    index = fake_repo / "docs/zh/README.md"
    text = index.read_text(encoding="utf-8").replace("- [接口](reference/api-reference.md)\n", "")
    text = text.replace(
        "## 操作指南（How-to）\n\n",
        "## 操作指南（How-to）\n\n- [接口](reference/api-reference.md)\n",
    )
    _write(index, text)

    findings = _findings(checker, fake_repo, "nav-coverage")

    assert len(findings) == 1
    assert findings[0].path == "docs/zh/reference/api-reference.md"
    assert "expected the reference listing" in findings[0].message


def test_category_over_budget_needs_readme(checker: ModuleType, fake_repo: Path) -> None:
    for number in range(1, 12):
        relative = f"how-to/extra-{number}.md"
        _write(fake_repo / "docs/zh" / relative, PAGE.format(title=f"额外 {number}"))
        _write(fake_repo / "docs/en" / relative, PAGE.format(title=f"Extra {number}"))
        for index_path in (fake_repo / "docs/zh/README.md", fake_repo / "docs/en/README.md"):
            chinese = "docs/zh" in str(index_path)
            text = index_path.read_text(encoding="utf-8")
            anchor = "- [做一件事](how-to/do-thing.md)" if chinese else "- [Do a Thing](how-to/do-thing.md)"
            label = f"额外 {number}" if chinese else f"Extra {number}"
            _write(index_path, text.replace(anchor, f"{anchor}\n- [{label}]({relative})"))

    findings = _findings(checker, fake_repo, "category-index")

    assert len(findings) == 2
    assert {finding.path for finding in findings} == {"docs/zh/how-to/README.md", "docs/en/how-to/README.md"}

    _write(fake_repo / "docs/zh/how-to/README.md", "# 操作指南\n\n导读。\n")
    _write(fake_repo / "docs/en/how-to/README.md", "# How-to guides\n\nGuide.\n")

    assert _findings(checker, fake_repo, "category-index") == []


def test_cli_json_reports_violations(fake_repo: Path) -> None:
    (fake_repo / "docs/en/how-to/do-thing.md").unlink()

    result = subprocess.run(
        [sys.executable, str(CHECKER_PATH), "--root", str(fake_repo), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["errors"] >= 1
    assert any(item["rule"] == "bilingual-parity" for item in payload["findings"])


def test_cli_json_clean_tree_exits_zero(fake_repo: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(CHECKER_PATH), "--root", str(fake_repo), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["errors"] == 0


def test_readme_sections_use_document_order(checker: ModuleType, fake_repo: Path) -> None:
    readme = README_EN.replace("## Installation", "## Swapped").replace("## Quick Start", "## Installation")
    readme = readme.replace("## Swapped", "## Quick Start")
    _write(fake_repo / "README.md", readme)
    findings = checker.check_readme_sections(fake_repo)
    assert len(findings) == 1
    assert findings[0].line == readme.splitlines().index("## Quick Start") + 1
    assert "out of order" in findings[0].message


@pytest.mark.parametrize(
    ("requirement", "valid"),
    [
        ("openjiuwen>=1.0.0,<=1.2.00dev1", False),
        ("another-package>=1.0.0,<=1.2.0", False),
        ("other-openjiuwen>=1.0.0,<=1.2.0", False),
        ("openjiuwen>=1.0.0,<=1.2.0,!=1.1.0", False),
        ("openjiuwen <=1.2.0, >=1.0.0", True),
    ],
)
def test_version_checks_package_and_full_constraints(
    checker: ModuleType, fake_repo: Path, requirement: str, valid: bool
) -> None:
    _write(fake_repo / "README.zh.md", README_ZH.replace(OPENJIUWEN_DEPENDENCY, requirement))
    findings = checker.check_version_consistency(fake_repo)
    assert [f.path for f in findings] == ([] if valid else ["README.zh.md"])


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=root,
        text=True,
    ).strip()


@pytest.fixture()
def pr_repo(fake_repo: Path) -> Path:
    # Git before 2.28 lacks "init -b". Select the branch independently of the host default.
    _git(fake_repo, "init")
    _git(fake_repo, "symbolic-ref", "HEAD", "refs/heads/target")
    _git(fake_repo, "add", ".")
    _git(fake_repo, "commit", "-m", "initial")
    _git(fake_repo, "checkout", "-b", "pr")
    return fake_repo


@pytest.mark.parametrize(
    ("path", "subject", "pr_title", "requires_docs"),
    [
        ("jiuwensymbiosis/api/actions.py", "Update actions", "", True),
        ("configs/robots/piper/piper.yaml", "Change mode", "", True),
        ("internal.py", "feat(robot)!: add movement", "", True),
        ("internal.py", "Implement movement", "feat: add movement", True),
        ("tests/test_demo.py", "test: cover movement", "", False),
    ],
)
def test_feature_docs_gate(
    checker: ModuleType, pr_repo: Path, path: str, subject: str, pr_title: str, requires_docs: bool
) -> None:
    _write(pr_repo / path, "change")
    _git(pr_repo, "add", path)
    _git(pr_repo, "commit", "-m", subject)
    findings = checker.check_feature_docs(pr_repo, "target", pr_title)
    assert [f.rule for f in findings] == (["feature-docs"] if requires_docs else [])


def test_feature_docs_cli_compares_only_pr_changes(checker: ModuleType, pr_repo: Path, capsys) -> None:
    _git(pr_repo, "checkout", "target")
    _write(pr_repo / "docs/en/reference/api-reference.md", "# API\n\nTarget branch changes.")
    _git(pr_repo, "commit", "-am", "docs: target changes")
    _git(pr_repo, "checkout", "pr")
    _write(pr_repo / "jiuwensymbiosis/cli.py", "pass")
    _git(pr_repo, "add", ".")
    _git(pr_repo, "commit", "-m", "Extend CLI")

    args = ["--root", str(pr_repo), "--pr-base", "target", "--json"]
    assert checker.main(args) == 1
    assert "feature-docs" in {f["rule"] for f in json.loads(capsys.readouterr().out)["findings"]}

    _write(pr_repo / "docs/en/reference/api-reference.md", "# API\n\nPR changes.")
    _git(pr_repo, "commit", "-am", "docs: describe CLI change")
    assert checker.main(args) == 0
    assert checker.main(["--root", str(pr_repo), "--pr-base", "missing-base"]) == 2


@pytest.mark.parametrize(
    "changed",
    [
        "scripts/custom.py",
        "jiuwensymbiosis/runtime/spatial/cli.py",
        "pyproject.toml",
    ],
)
def test_installed_cli_gate(checker, pr_repo, changed):
    project = pr_repo / "pyproject.toml"
    with project.open("a") as fp:
        fp.write('\n[project.scripts]\ncustom = "scripts.custom:main"\n')
    _git(pr_repo, "add", ".")
    _git(pr_repo, "commit", "-m", "declare installed command")
    _git(pr_repo, "branch", "installed")
    if changed == "pyproject.toml":
        project.write_text(project.read_text().replace("scripts.custom:main", "scripts.other:main"))
    else:
        _write(pr_repo / changed, "pass")
    _git(pr_repo, "add", ".")
    _git(pr_repo, "commit", "-m", "Adjust command")
    assert [f.path for f in checker.check_feature_docs(pr_repo, "installed", "")] == [changed]


def test_nested_source_export_ignores_parent_tags(checker: ModuleType, pr_repo: Path) -> None:
    _git(pr_repo, "tag", "v9.9.9")
    export = pr_repo / "export"
    export.mkdir()
    assert "v9.9.9" in checker._local_tags(pr_repo)
    assert checker._local_tags(export) == []
