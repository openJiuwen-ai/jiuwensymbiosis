#!/usr/bin/env python3
"""Documentation governance checks for the openJiuwen repository layout.

The checker is dependency-free (Python 3.11 standard library only, no network)
so GitCode Actions can run it on a bare interpreter. It implements the
openJiuwen "各仓资料体系治理规范" rules:

``readme-sections``
    ``README.md`` and ``README.zh.md`` contain the seven required sections in
    order: project positioning, core features, related documents, environment
    requirements, installation, quick start, license. Project positioning is
    satisfied by a matching heading or, as these READMEs do, by a non-empty
    intro paragraph between the H1 title and the first H2. Core features must
    have 3-5 top-level bullets.
``bilingual-parity``
    Markdown paths under ``docs/zh`` and ``docs/en`` mirror each other. The
    language-root ``README.md`` files are indexes rather than translated pages,
    so they are excluded; intentional exceptions go into
    ``BILINGUAL_ALLOWLIST`` as repository-relative paths (empty by default).
``nav-coverage``
    Every page under ``docs/zh`` and ``docs/en`` (except the language-root
    ``README.md``) is listed under the matching Diátaxis category heading of
    its own language index (``docs/zh/README.md`` or ``docs/en/README.md``),
    and ``docs/README.md`` links both language indexes.
``category-index``
    A Diátaxis category with more than ten pages carries its own
    ``README.md`` index in both languages.
``naming``
    Markdown filenames under ``docs`` are kebab-case ASCII with at most four
    words. Tutorial pages start with a two-digit prefix (``01-``); other
    categories have no numeric prefix. ``README.md`` index files are exempt.
``heading-budget``
    Each page under ``docs`` has at most 20 headings below the H1 (``##`` to
    ``######``). Fenced code blocks and leading front matter are ignored.
``links``
    Relative Markdown links and image references in ``docs``, ``design``,
    ``README.md`` and ``README.zh.md`` resolve to existing paths. External
    schemes and repository-external targets are skipped. Anchors are ignored
    for normal links; a ``#anchor``-only link whose fragment matches no heading
    in the same file is a warning.
``freshness``
    Pages under ``docs`` and ``design`` whose last commit is older than 30 days
    are reported as warnings, so stale content surfaces during review instead of
    silently ageing. Skipped when git history is unavailable.
``version-consistency``
    The ``openjiuwen`` constraint from ``pyproject.toml`` ``[project].
    dependencies`` appears verbatim, or with the same set of version clauses,
    in the requirements section of both READMEs. A static ``version`` lower
    than the highest local ``v*`` git tag is a warning.

With ``--pr-base REF``, ``feature-docs`` checks the changes introduced by the
current branch for a user documentation update alongside features and public
interface changes.

Errors fail the run, warnings do not. Exit codes: 0 = pass, 1 = violations,
2 = usage or internal error. Usage::

    python3 scripts/check_docs.py [--root PATH] [--json] [--skip RULE ...]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
from urllib.parse import unquote

logger = logging.getLogger(__name__)

ERROR = "error"
WARNING = "warning"

EXIT_OK = 0
EXIT_VIOLATIONS = 1
EXIT_USAGE = 2

RULE_NAMES: tuple[str, ...] = (
    "readme-sections",
    "bilingual-parity",
    "nav-coverage",
    "category-index",
    "naming",
    "heading-budget",
    "links",
    "version-consistency",
    "freshness",
    "feature-docs",
)

MAX_HEADINGS_BELOW_H1 = 20
MAX_PAGES_WITHOUT_CATEGORY_INDEX = 10
FRESHNESS_DAYS = 30
MAX_FILENAME_WORDS = 4
MAX_CORE_FEATURE_BULLETS = 5
MIN_CORE_FEATURE_BULLETS = 3

DOCS_LANGUAGE_ROOTS: tuple[str, ...] = ("docs/zh", "docs/en")
CATEGORY_NAMES: tuple[str, ...] = ("tutorial", "how-to", "reference", "explanation")

# Intentional bilingual exceptions, expressed as repository-relative paths
# under docs/zh or docs/en (e.g. "docs/zh/reference/legacy.md"). Kept empty on
# purpose: every page must have a counterpart in the other language.
BILINGUAL_ALLOWLIST: frozenset[str] = frozenset()

# Keywords are matched case-insensitively as substrings of the normalized
# heading text. Both languages are accepted in either README.
README_SECTION_LABELS: dict[str, str] = {
    "positioning": "project positioning",
    "core-features": "core features",
    "related-documents": "related documents",
    "requirements": "environment requirements",
    "installation": "installation",
    "quick-start": "quick start",
    "license": "license",
}

README_SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "positioning": ("positioning", "overview", "about", "introduction", "what is", "定位", "概述", "简介"),
    "core-features": ("core feature", "key feature", "features", "核心特性", "主要特性", "功能特性", "核心功能"),
    "related-documents": ("related document", "documentation", "related docs", "相关文档", "文档中心", "相关资料"),
    "requirements": ("requirement", "prerequisite", "environment", "环境要求", "前置条件", "运行环境"),
    "installation": ("installation", "install", "安装", "部署"),
    "quick-start": ("quick start", "quickstart", "getting started", "快速开始", "快速上手", "快速入门"),
    "license": ("license", "licence", "许可证", "许可协议", "开源协议"),
}

README_SECTION_ORDER: tuple[str, ...] = tuple(README_SECTION_LABELS)

_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_HEADING_RE = re.compile(r"^ {0,3}(?P<level>#{1,6})[ \t]+(?P<text>.*?)[ \t]*#*[ \t]*$")
_TOP_LEVEL_BULLET_RE = re.compile(r"^(?:[-*+]|\d{1,3}[.)])[ \t]+\S")
_INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*(?P<target><[^>\n]*>|[^)\s]+)(?:\s+[^)]*)?\)")
_REF_DEF_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(?P<target><[^>\s]*>|\S+)")
_EXPLICIT_ANCHOR_RE = re.compile(r"<a\s+(?:id|name)=\"(?P<anchor>[^\"]+)\"", re.IGNORECASE)
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_DEPENDENCY_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*(?P<specifier>.*)$")
_VERSION_CLAUSE = r"(?:===|==|>=|<=|~=|!=|>|<)\s*[0-9][0-9A-Za-z.*+!_-]*"
_MENTION_RE = re.compile(
    rf"(?<![a-z0-9._-])openjiuwen\s*({_VERSION_CLAUSE}(?:\s*,\s*{_VERSION_CLAUSE})*)",
    re.IGNORECASE,
)
_KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_TUTORIAL_NAME_RE = re.compile(r"^\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*$")
_NUMERIC_PREFIX_RE = re.compile(r"^\d")

_FEATURE_SUBJECT = re.compile(r"^feat(?:\([^)]*\))?!?:", re.IGNORECASE)
_PUBLIC_INTERFACES = (
    "jiuwensymbiosis/api/*.py",
    "jiuwensymbiosis/cli.py",
    # Installed console scripts that delegate parsing to another module or script.
    "jiuwensymbiosis/runtime/spatial/cli.py",
    "jiuwensymbiosis_gui/launcher.py",
    "examples/run_task.py",
    "scripts/calibrate/_cli_common.py",
    "scripts/calibrate/calibrate_hand_eye.py",
    "jiuwensymbiosis/contracts.py",
    "jiuwensymbiosis/env/base.py",
    "jiuwensymbiosis/env/protocol.py",
    "jiuwensymbiosis/adapters/*/api.py",
    "jiuwensymbiosis/adapters/*/env.py",
    "jiuwensymbiosis/adapters/*/config.py",
    "jiuwensymbiosis/agent/*config.py",
    "configs/*.yaml",
    "configs/*.yml",
    "configs/*.json",
)


@dataclass(frozen=True)
class Finding:
    """One rule violation or warning, anchored at a repository-relative path."""

    rule: str
    severity: str
    path: str
    line: int | None
    message: str

    def location(self) -> str:
        """Render the ``file:line`` location used by the text report."""
        if self.line is None:
            return self.path
        return f"{self.path}:{self.line}"

    def as_dict(self) -> dict[str, object]:
        """Machine-readable form used by ``--json``."""
        return {
            "rule": self.rule,
            "severity": self.severity,
            "path": self.path,
            "line": self.line,
            "message": self.message,
        }


@dataclass(frozen=True)
class Heading:
    """A Markdown ATX heading outside fenced code and front matter."""

    level: int
    text: str
    line: int


@dataclass(frozen=True)
class HeadingSpan:
    """A heading plus the exclusive line bound of its section body."""

    heading: Heading
    end_line: int


@dataclass(frozen=True)
class _Dependency:
    """A parsed ``[project].dependencies`` entry."""

    name: str
    specifier: str
    as_declared: str
    line: int | None


@dataclass(frozen=True)
class _IndexLink:
    """A link found in ``docs/README.md`` with its language/category bucket."""

    line: int
    target: str
    language: str | None
    category: str | None


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8-sig", errors="replace").splitlines()


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _iter_markdown(base: Path) -> list[Path]:
    """Return Markdown files below *base*, sorted for deterministic output."""
    if not base.is_dir():
        return []
    return sorted(
        (path for path in base.rglob("*") if path.is_file() and path.suffix.lower() == ".md"),
        key=lambda path: path.as_posix(),
    )


def _iter_unfenced_lines(lines: Sequence[str]) -> Iterator[tuple[int, str]]:
    """Yield ``(line_number, text)`` outside fenced blocks and front matter."""
    fence: str | None = None
    index = 0
    if lines and lines[0].strip() == "---":
        for candidate in range(1, len(lines)):
            if lines[candidate].strip() in {"---", "..."}:
                index = candidate + 1
                break
    while index < len(lines):
        text = lines[index]
        match = _FENCE_RE.match(text)
        if match:
            token = match.group("fence")
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not match.group("info").strip():
                fence = None
            index += 1
            continue
        if fence is None:
            yield index + 1, text
        index += 1


def parse_headings(lines: Sequence[str]) -> list[Heading]:
    """Parse ATX headings, ignoring fenced code blocks and front matter."""
    headings: list[Heading] = []
    for line_number, text in _iter_unfenced_lines(lines):
        match = _HEADING_RE.match(text)
        if match is None:
            continue
        heading_text = match.group("text").strip()
        if heading_text:
            headings.append(Heading(level=len(match.group("level")), text=heading_text, line=line_number))
    return headings


def _heading_spans(headings: Sequence[Heading], line_count: int) -> list[HeadingSpan]:
    spans: list[HeadingSpan] = []
    for index, heading in enumerate(headings):
        end_line = line_count + 1
        next_index = index + 1
        for later in headings[next_index:]:
            if later.level <= heading.level:
                end_line = later.line
                break
        spans.append(HeadingSpan(heading=heading, end_line=end_line))
    return spans


def _normalize_heading(text: str) -> str:
    """Strip inline Markdown and lowercase a heading for keyword matching."""
    stripped = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    stripped = re.sub(r"[*_`~]", "", stripped)
    return stripped.strip().lower()


def _slugify(text: str) -> str:
    """Approximate the GitHub anchor slug used by rendered Markdown pages."""
    stripped = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    stripped = re.sub(r"[`*_~]", "", stripped).strip().lower()
    stripped = re.sub(r"[^\w\s-]", "", stripped, flags=re.UNICODE)
    return re.sub(r"\s+", "-", stripped)


def _readme_sections(lines: Sequence[str]) -> tuple[dict[str, HeadingSpan], list[Heading]]:
    """Map required README sections to their heading span, in document order."""
    headings = parse_headings(lines)
    spans_by_line = {span.heading.line: span for span in _heading_spans(headings, len(lines))}
    sections: dict[str, HeadingSpan] = {}
    for heading in headings:
        if heading.level != 2:
            continue
        normalized = _normalize_heading(heading.text)
        for key in README_SECTION_ORDER:
            if key in sections:
                continue
            if any(keyword in normalized for keyword in README_SECTION_KEYWORDS[key]):
                sections[key] = spans_by_line[heading.line]
                break
    return sections, headings


def _has_intro_positioning(lines: Sequence[str], headings: Sequence[Heading]) -> bool:
    """Accept a prose intro between the H1 title and the first H2 as positioning."""
    title = next((heading for heading in headings if heading.level == 1), None)
    first_section = next((heading for heading in headings if heading.level == 2), None)
    start = title.line if title is not None else 0
    end = first_section.line if first_section is not None else len(lines) + 1
    for index in range(start, end - 1):
        text = lines[index].strip()
        if not text or text.startswith(("#", "<!--", "|", ">", "[")):
            continue
        return True
    return False


def _bullet_lines(lines: Sequence[str], span: HeadingSpan) -> list[int]:
    """Line numbers of top-level list items inside a section body."""
    bullets: list[int] = []
    for line_number, text in _iter_unfenced_lines(lines):
        if line_number <= span.heading.line or line_number >= span.end_line:
            continue
        if _TOP_LEVEL_BULLET_RE.match(text):
            bullets.append(line_number)
    return bullets


def check_readme_sections(root: Path) -> list[Finding]:
    """Rule a: required sections, order, and core-feature bullet count."""
    findings: list[Finding] = []
    for readme_name in ("README.md", "README.zh.md"):
        path = root / readme_name
        if not path.is_file():
            findings.append(Finding("readme-sections", ERROR, readme_name, None, "required README file is missing"))
            continue
        lines = _read_lines(path)
        sections, headings = _readme_sections(lines)
        for key in README_SECTION_ORDER:
            if key in sections:
                continue
            if key == "positioning" and _has_intro_positioning(lines, headings):
                continue
            label = README_SECTION_LABELS[key]
            findings.append(
                Finding("readme-sections", ERROR, readme_name, None, f"missing required section '{label}'"),
            )
        highest_position = -1
        highest_key: str | None = None
        for key in README_SECTION_ORDER:
            span = sections.get(key)
            if span is None:
                continue
            position = span.heading.line
            if position < highest_position and highest_key is not None:
                findings.append(
                    Finding(
                        "readme-sections",
                        ERROR,
                        readme_name,
                        span.heading.line,
                        f"section '{README_SECTION_LABELS[key]}' is out of order; "
                        f"it must appear after '{README_SECTION_LABELS[highest_key]}'",
                    ),
                )
            else:
                highest_position = position
                highest_key = key
        features = sections.get("core-features")
        if features is not None:
            count = len(_bullet_lines(lines, features))
            if not MIN_CORE_FEATURE_BULLETS <= count <= MAX_CORE_FEATURE_BULLETS:
                findings.append(
                    Finding(
                        "readme-sections",
                        ERROR,
                        readme_name,
                        features.heading.line,
                        f"core features section has {count} top-level bullet(s); "
                        f"expected {MIN_CORE_FEATURE_BULLETS}-{MAX_CORE_FEATURE_BULLETS}",
                    ),
                )
    return findings


def check_bilingual_parity(root: Path) -> list[Finding]:
    """Rule b: docs/zh and docs/en contain the same Markdown paths."""
    findings: list[Finding] = []
    page_sets: dict[str, set[str]] = {}
    for language_root in DOCS_LANGUAGE_ROOTS:
        base = root / language_root
        if not base.is_dir():
            findings.append(
                Finding("bilingual-parity", ERROR, f"{language_root}/", None, "documentation language root is missing"),
            )
            continue
        page_sets[language_root] = {
            path.relative_to(base).as_posix() for path in _iter_markdown(base) if path.name.lower() != "readme.md"
        }
    if len(page_sets) != len(DOCS_LANGUAGE_ROOTS):
        return findings
    chinese_pages = page_sets["docs/zh"]
    english_pages = page_sets["docs/en"]
    for relative_path in sorted(chinese_pages - english_pages):
        source = f"docs/zh/{relative_path}"
        if source in BILINGUAL_ALLOWLIST:
            continue
        findings.append(
            Finding(
                "bilingual-parity",
                ERROR,
                source,
                None,
                f"no English counterpart; expected docs/en/{relative_path}",
            ),
        )
    for relative_path in sorted(english_pages - chinese_pages):
        source = f"docs/en/{relative_path}"
        if source in BILINGUAL_ALLOWLIST:
            continue
        findings.append(
            Finding(
                "bilingual-parity",
                ERROR,
                source,
                None,
                f"no Chinese counterpart; expected docs/zh/{relative_path}",
            ),
        )
    return findings


def _language_of_stack(stack: Sequence[Heading]) -> str | None:
    for heading in reversed(stack):
        normalized = _normalize_heading(heading.text)
        if "中文" in normalized or "chinese" in normalized:
            return "zh"
        if "english" in normalized or "英文" in normalized:
            return "en"
    return None


def _category_of_title(text: str) -> str | None:
    normalized = _normalize_heading(text)
    if "tutorial" in normalized or "教程" in normalized:
        return "tutorial"
    if "how-to" in normalized or "how to" in normalized or "操作指南" in normalized:
        return "how-to"
    if "reference" in normalized or "参考" in normalized:
        return "reference"
    if "explanation" in normalized or "解释" in normalized:
        return "explanation"
    return None


def _category_of_stack(stack: Sequence[Heading]) -> str | None:
    for heading in reversed(stack):
        category = _category_of_title(heading.text)
        if category is not None:
            return category
    return None


def _parse_index_links(lines: Sequence[str], language_override: str | None = None) -> list[_IndexLink]:
    """Collect index links with their enclosing language/category.

    ``language_override`` pins the language for per-language indexes, which do
    not repeat a language heading on every category.
    """
    headings = parse_headings(lines)
    heading_by_line = {heading.line: heading for heading in headings}
    targets_by_line: dict[int, list[str]] = {}
    for line_number, target in _iter_links(lines):
        targets_by_line.setdefault(line_number, []).append(target)
    links: list[_IndexLink] = []
    stack: list[Heading] = []
    for line_number in range(1, len(lines) + 1):
        heading = heading_by_line.get(line_number)
        if heading is not None:
            while stack and stack[-1].level >= heading.level:
                stack.pop()
            stack.append(heading)
        for target in targets_by_line.get(line_number, []):
            links.append(
                _IndexLink(
                    line=line_number,
                    target=target,
                    language=language_override or _language_of_stack(stack),
                    category=_category_of_stack(stack),
                ),
            )
    return links


def _resolve_target(root: Path, source: Path, raw_target: str) -> Path | None:
    """Resolve a relative link target to an existing local path, if any."""
    target = _clean_target(raw_target)
    if not target or target.startswith(("#", "//")):
        return None
    if _SCHEME_RE.match(target) or target.startswith(("~", "$")):
        return None
    path_part = target.split("#", 1)[0].split("?", 1)[0].strip()
    if not path_part:
        return None
    if path_part.startswith("/"):
        resolved = root / path_part.lstrip("/")
    else:
        resolved = source.parent / path_part
    resolved = Path(os.path.normpath(str(resolved)))
    if not _is_within(resolved, root):
        return None
    return resolved


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


LANGUAGE_INDEXES: dict[str, str] = {"zh": "docs/zh/README.md", "en": "docs/en/README.md"}


def _collect_index_links(root: Path) -> list[tuple[str, _IndexLink]]:
    """Resolve links from the landing page and both language indexes."""
    edges: list[tuple[str, _IndexLink]] = []
    sources: list[tuple[Path, str | None]] = [(root / "docs" / "README.md", None)]
    for language, relative in LANGUAGE_INDEXES.items():
        sources.append((root / relative, language))
    for index_path, language_override in sources:
        if not index_path.is_file():
            continue
        for index_link in _parse_index_links(_read_lines(index_path), language_override):
            resolved = _resolve_target(root, index_path, index_link.target)
            if resolved is None or not resolved.is_file():
                continue
            edges.append((_relative(root, resolved), index_link))
    return edges


def check_nav_coverage(root: Path) -> list[Finding]:
    """Rule c: every localized page is listed in its language index by category."""
    findings: list[Finding] = []
    landing = root / "docs" / "README.md"
    if not landing.is_file():
        return [Finding("nav-coverage", ERROR, "docs/README.md", None, "documentation index is missing")]
    for language, relative in LANGUAGE_INDEXES.items():
        if not (root / relative).is_file():
            findings.append(
                Finding("nav-coverage", ERROR, relative, None, f"missing {language} documentation index"),
            )
    resolved_links = _collect_index_links(root)
    for language, relative in LANGUAGE_INDEXES.items():
        index_file = root / relative
        if not index_file.is_file():
            continue
        landing_source = "docs/README.md"
        linked_from_landing = any(
            target == relative and link.language in (None, language) for target, link in resolved_links
        )
        if not linked_from_landing:
            findings.append(
                Finding(
                    "nav-coverage",
                    ERROR,
                    landing_source,
                    None,
                    f"{landing_source} does not link the {language} index {relative}",
                ),
            )
    for language_root in DOCS_LANGUAGE_ROOTS:
        base = root / language_root
        if not base.is_dir():
            continue
        language = Path(language_root).name
        for page in _iter_markdown(base):
            if page.name.lower() == "readme.md":
                continue
            page_relative = _relative(root, page)
            page_parts = page.relative_to(base).parts
            category = next((part for part in page_parts if part in CATEGORY_NAMES), None)
            matches = [link for target, link in resolved_links if target == page_relative]
            if not matches:
                findings.append(
                    Finding(
                        "nav-coverage",
                        ERROR,
                        page_relative,
                        None,
                        f"not linked from {LANGUAGE_INDEXES[language]}",
                    ),
                )
                continue
            if category is None:
                continue
            if any(link.category == category and link.language == language for link in matches):
                continue
            first = matches[0]
            findings.append(
                Finding(
                    "nav-coverage",
                    ERROR,
                    page_relative,
                    None,
                    f"linked only from a {first.category or 'non-category'} listing of "
                    f"the {first.language or 'unknown'} index; expected the {category} listing of "
                    f"{LANGUAGE_INDEXES[language]}",
                ),
            )
    return findings


def check_category_index(root: Path) -> list[Finding]:
    """Rule h: a category with more than ten pages carries its own README index."""
    findings: list[Finding] = []
    for language_root in DOCS_LANGUAGE_ROOTS:
        base = root / language_root
        if not base.is_dir():
            continue
        for category in CATEGORY_NAMES:
            directory = base / category
            if not directory.is_dir():
                continue
            pages = [page for page in _iter_markdown(directory) if page.name.lower() != "readme.md"]
            if len(pages) <= MAX_PAGES_WITHOUT_CATEGORY_INDEX:
                continue
            index_path = directory / "README.md"
            if index_path.is_file():
                continue
            findings.append(
                Finding(
                    "category-index",
                    ERROR,
                    _relative(root, index_path),
                    None,
                    f"{len(pages)} pages in this category exceed the budget of "
                    f"{MAX_PAGES_WITHOUT_CATEGORY_INDEX} without a category README",
                ),
            )
    return findings


def check_naming(root: Path) -> list[Finding]:
    """Rule d: kebab-case filenames, tutorial numeric prefixes, word budget."""
    findings: list[Finding] = []
    for path in _iter_markdown(root / "docs"):
        if path.stem.lower() == "readme":
            continue
        relative_path = _relative(root, path)
        if path.suffix != ".md":
            findings.append(
                Finding("naming", ERROR, relative_path, None, "markdown extension must be lowercase '.md'"),
            )
            continue
        stem = path.stem
        in_tutorial = "tutorial" in path.relative_to(root).parts
        if in_tutorial:
            if not _TUTORIAL_NAME_RE.match(stem):
                findings.append(
                    Finding(
                        "naming",
                        ERROR,
                        relative_path,
                        None,
                        "tutorial page filename must be a two-digit prefix plus kebab-case ASCII words "
                        "(for example '01-quick-start')",
                    ),
                )
                continue
            word_count = len(stem[3:].split("-"))
        else:
            if _NUMERIC_PREFIX_RE.match(stem):
                findings.append(
                    Finding(
                        "naming",
                        ERROR,
                        relative_path,
                        None,
                        "non-tutorial page filename must not start with a numeric prefix",
                    ),
                )
                continue
            if not _KEBAB_RE.match(stem):
                findings.append(
                    Finding(
                        "naming",
                        ERROR,
                        relative_path,
                        None,
                        "filename must be kebab-case ASCII (lowercase words joined by hyphens)",
                    ),
                )
                continue
            word_count = len(stem.split("-"))
        if word_count > MAX_FILENAME_WORDS:
            findings.append(
                Finding(
                    "naming",
                    ERROR,
                    relative_path,
                    None,
                    f"filename has {word_count} words; at most {MAX_FILENAME_WORDS} are allowed",
                ),
            )
    return findings


def check_heading_budget(root: Path) -> list[Finding]:
    """Rule e: at most 20 real headings below the H1 on each docs page."""
    findings: list[Finding] = []
    for path in _iter_markdown(root / "docs"):
        lines = _read_lines(path)
        headings = [heading for heading in parse_headings(lines) if heading.level >= 2]
        if len(headings) <= MAX_HEADINGS_BELOW_H1:
            continue
        first_excess = headings[MAX_HEADINGS_BELOW_H1]
        findings.append(
            Finding(
                "heading-budget",
                ERROR,
                _relative(root, path),
                first_excess.line,
                f"{len(headings)} headings below the H1 exceed the budget of {MAX_HEADINGS_BELOW_H1} "
                f"(first excess heading: '{first_excess.text}')",
            ),
        )
    return findings


def _clean_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    return unquote(target)


def _iter_links(lines: Sequence[str]) -> Iterator[tuple[int, str]]:
    """Yield ``(line_number, target)`` for inline links, images, and definitions."""
    for line_number, text in _iter_unfenced_lines(lines):
        cleaned = re.sub(r"`[^`\n]*`", "", text)
        for match in _INLINE_LINK_RE.finditer(cleaned):
            yield line_number, match.group("target")
        definition = _REF_DEF_RE.match(cleaned)
        if definition is not None:
            yield line_number, definition.group("target")


def check_links(root: Path) -> list[Finding]:
    """Rule f: relative Markdown links resolve; orphan anchors warn."""
    findings: list[Finding] = []
    for path in _link_source_files(root):
        relative_path = _relative(root, path)
        lines = _read_lines(path)
        anchors: set[str] | None = None
        for line_number, raw_target in _iter_links(lines):
            target = _clean_target(raw_target)
            if not target:
                continue
            if target.startswith("#"):
                fragment = target[1:].strip()
                if not fragment:
                    continue
                if anchors is None:
                    anchors = {_slugify(heading.text) for heading in parse_headings(lines)}
                    anchors |= set(_EXPLICIT_ANCHOR_RE.findall("\n".join(lines)))
                if fragment not in anchors:
                    findings.append(
                        Finding(
                            "links",
                            WARNING,
                            relative_path,
                            line_number,
                            f"anchor '#{fragment}' does not match any heading in this file",
                        ),
                    )
                continue
            resolved = _resolve_target(root, path, target)
            if resolved is None:
                continue
            if not resolved.exists():
                findings.append(
                    Finding(
                        "links",
                        ERROR,
                        relative_path,
                        line_number,
                        f"relative link target does not exist: {target}",
                    ),
                )
    return findings


def _link_source_files(root: Path) -> list[Path]:
    sources = [path for path in (root / "README.md", root / "README.zh.md") if path.is_file()]
    for relative_root in ("docs", "design"):
        sources.extend(_iter_markdown(root / relative_root))
    return sorted(set(sources), key=lambda path: path.as_posix())


def _find_line(text: str, needle: str) -> int | None:
    for index, line in enumerate(text.splitlines(), 1):
        if needle in line:
            return index
    return None


def _find_dependency(pyproject_text: str, data: dict[str, object], wanted: str) -> _Dependency | None:
    project = data.get("project")
    if not isinstance(project, dict):
        return None
    dependencies = project.get("dependencies")
    if not isinstance(dependencies, list):
        return None
    for entry in dependencies:
        if not isinstance(entry, str):
            continue
        match = _DEPENDENCY_RE.match(entry.strip())
        if match is None:
            continue
        name = match.group("name").strip()
        if name.lower() != wanted.lower():
            continue
        return _Dependency(
            name=name,
            specifier=match.group("specifier").strip(),
            as_declared=entry.strip(),
            line=_find_line(pyproject_text, name),
        )
    return None


def _version_clauses(specifier: str) -> set[str]:
    """Compare every clause, ignoring whitespace and comma-separated ordering."""
    return set(re.sub(r"\s+", "", specifier).split(","))


def _static_version(pyproject_text: str, project: dict[str, object]) -> tuple[str, int] | None:
    declared = project.get("version")
    if not isinstance(declared, str):
        return None
    pattern = re.compile(r"^\s*version\s*=\s*[\"']" + re.escape(declared) + r"[\"']\s*$")
    for index, line in enumerate(pyproject_text.splitlines(), 1):
        if pattern.match(line):
            return declared, index
    return None


def _version_tuple(value: str) -> tuple[int, ...]:
    numbers = re.findall(r"\d+", value)
    return tuple(int(number) for number in numbers)


def _is_lower(left: tuple[int, ...], right: tuple[int, ...]) -> bool:
    width = max(len(left), len(right))
    padded_left = left + (0,) * (width - len(left))
    padded_right = right + (0,) * (width - len(right))
    return padded_left < padded_right


def _local_tags(root: Path) -> list[str]:
    # A source export nested in another checkout must not inherit its release tags.
    if not (root / ".git").exists():
        return []
    git = shutil.which("git")
    if git is None:
        return []
    try:
        completed = subprocess.run(
            [git, "tag", "--list", "v*"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def check_freshness(root: Path) -> list[Finding]:
    """Rule i: report pages whose last commit is older than the freshness budget."""
    findings: list[Finding] = []
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        return findings
    budget = FRESHNESS_DAYS * 24 * 60 * 60
    now = int(_now_epoch())
    paths: list[Path] = []
    for relative_root in ("docs", "design"):
        if (root / relative_root).is_dir():
            paths.extend(_iter_markdown(root / relative_root))
    for path in sorted(paths):
        last_commit = _last_commit_epoch(git, root, path)
        if last_commit is None:
            continue
        age = now - last_commit
        if age <= budget:
            continue
        findings.append(
            Finding(
                "freshness",
                WARNING,
                _relative(root, path),
                None,
                f"last updated {age // (24 * 60 * 60)} days ago; the freshness budget is {FRESHNESS_DAYS} days",
            ),
        )
    return findings


def _now_epoch() -> float:
    import time

    return time.time()


def _last_commit_epoch(git: str, root: Path, path: Path) -> int | None:
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, resolved git binary
            [git, "log", "-1", "--format=%ct", "--", str(path.relative_to(root))],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = result.stdout.strip()
    if result.returncode != 0 or not output.isdigit():
        return None
    return int(output)


def check_version_consistency(root: Path) -> list[Finding]:
    """Rule g: openjiuwen constraint parity and static-version vs. git tag."""
    import tomllib

    findings: list[Finding] = []
    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.is_file():
        return [Finding("version-consistency", ERROR, "pyproject.toml", None, "pyproject.toml is missing")]
    pyproject_text = pyproject_path.read_text(encoding="utf-8", errors="replace")
    try:
        data = tomllib.loads(pyproject_text)
    except tomllib.TOMLDecodeError as exc:
        return [
            Finding("version-consistency", ERROR, "pyproject.toml", None, f"cannot parse pyproject.toml: {exc}"),
        ]
    dependency = _find_dependency(pyproject_text, data, "openjiuwen")
    if dependency is None:
        findings.append(
            Finding(
                "version-consistency",
                ERROR,
                "pyproject.toml",
                _find_line(pyproject_text, "openjiuwen"),
                "pyproject.toml [project].dependencies does not declare openjiuwen",
            ),
        )
        return findings
    declaration = _version_clauses(dependency.specifier)
    for readme_name in ("README.md", "README.zh.md"):
        readme_path = root / readme_name
        if not readme_path.is_file():
            continue
        readme_lines = _read_lines(readme_path)
        sections, _headings = _readme_sections(readme_lines)
        requirements = sections.get("requirements")
        if requirements is None:
            continue
        start = requirements.heading.line
        stop = requirements.end_line - 1
        section_lines = readme_lines[start:stop]
        mentions = _readme_constraint_mentions(section_lines, requirements.heading.line + 1)
        if not mentions:
            findings.append(
                Finding(
                    "version-consistency",
                    ERROR,
                    readme_name,
                    requirements.heading.line,
                    f"environment requirements do not declare the openjiuwen constraint '{dependency.as_declared}'",
                ),
            )
            continue
        for line, specifier in mentions:
            if _version_clauses(specifier) != declaration:
                findings.append(
                    Finding(
                        "version-consistency",
                        ERROR,
                        readme_name,
                        line,
                        f"environment requirements declare 'openjiuwen{specifier}' but pyproject.toml "
                        f"declares '{dependency.as_declared}'",
                    ),
                )
    project = data.get("project")
    if isinstance(project, dict):
        static = _static_version(pyproject_text, {str(key): value for key, value in project.items()})
        if static is not None:
            version, version_line = static
            tags = _local_tags(root)
            if tags:
                highest_tag = max(tags, key=lambda tag: _version_tuple(tag))
                if _is_lower(_version_tuple(version), _version_tuple(highest_tag)):
                    findings.append(
                        Finding(
                            "version-consistency",
                            WARNING,
                            "pyproject.toml",
                            version_line,
                            f"static version {version} is lower than the highest local v* tag {highest_tag}",
                        ),
                    )
    return findings


def _readme_constraint_mentions(section_lines: Sequence[str], first_line_number: int) -> list[tuple[int, str]]:
    mentions: list[tuple[int, str]] = []
    for offset, line in enumerate(section_lines):
        for match in _MENTION_RE.finditer(line):
            mentions.append((first_line_number + offset, match.group(1).strip()))
    return mentions


def _installed_scripts(root: Path, ref: str) -> dict[str, str]:
    import tomllib

    result = subprocess.run(["git", "show", f"{ref}:pyproject.toml"], cwd=root, capture_output=True, text=True)
    if result.returncode:
        return {}
    return dict(tomllib.loads(result.stdout).get("project", {}).get("scripts", {}))


def check_feature_docs(root: Path, base: str, title: str) -> list[Finding]:
    """Compare the PR head with its merge base so target-only edits cannot satisfy the gate."""
    ancestor = subprocess.check_output(["git", "merge-base", "--", base, "HEAD"], cwd=root, text=True).strip()
    changed = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", "-z", ancestor, "HEAD", "--"], cwd=root
    )
    paths = [os.fsdecode(path) for path in changed.split(b"\0") if path]
    if not paths:
        return []
    for path in paths:
        if path in ("README.md", "README.zh.md") or (path.startswith(("docs/", "examples/")) and path.endswith(".md")):
            return []
    current = _installed_scripts(root, "HEAD")
    previous = _installed_scripts(root, ancestor) if "pyproject.toml" in paths else current
    modules = {target.split(":")[0].replace(".", "/") for target in (*previous.values(), *current.values())}
    public_paths = {module + suffix for module in modules for suffix in (".py", "/__init__.py")}
    public_path = next(
        (
            p
            for p in paths
            if p in public_paths or any(fnmatch.fnmatchcase(p, pattern) for pattern in _PUBLIC_INTERFACES)
        ),
        None,
    )
    if previous != current:
        public_path = "pyproject.toml"
    subjects = subprocess.check_output(
        ["git", "log", "--no-merges", "--format=%s", f"{ancestor}..HEAD", "--"], cwd=root, text=True, errors="replace"
    )
    if public_path or any(_FEATURE_SUBJECT.match(subject) for subject in [title, *subjects.splitlines()]):
        return [
            Finding(
                "feature-docs",
                ERROR,
                public_path or "HEAD",
                None,
                "feature or public-interface change needs a user documentation update in the same PR",
            )
        ]
    return []


_CHECKS: dict[str, Callable[[Path], list[Finding]]] = {
    "readme-sections": check_readme_sections,
    "bilingual-parity": check_bilingual_parity,
    "nav-coverage": check_nav_coverage,
    "category-index": check_category_index,
    "naming": check_naming,
    "heading-budget": check_heading_budget,
    "links": check_links,
    "version-consistency": check_version_consistency,
    "freshness": check_freshness,
}


def run_checks(
    root: Path, *, disabled_rules: frozenset[str] = frozenset(), pr_base: str | None = None, pr_title: str = ""
) -> list[Finding]:
    """Run every enabled rule against *root* and return the findings."""
    findings: list[Finding] = []
    for rule, check in _CHECKS.items():
        if rule in disabled_rules:
            continue
        findings.extend(check(root))
    if pr_base is not None and "feature-docs" not in disabled_rules:
        findings.extend(check_feature_docs(root, pr_base, pr_title))
    return findings


def _sorted_findings(findings: Sequence[Finding]) -> list[Finding]:
    rule_order = {rule: index for index, rule in enumerate(RULE_NAMES)}
    return sorted(
        findings,
        key=lambda finding: (
            rule_order.get(finding.rule, len(RULE_NAMES)),
            finding.severity != ERROR,
            finding.path,
            finding.line or 0,
            finding.message,
        ),
    )


def _write_text_report(root: Path, findings: Sequence[Finding], stream: TextIO) -> None:
    stream.write(f"Documentation governance check: {root}\n\n")
    ordered = _sorted_findings(findings)
    for rule in RULE_NAMES:
        rule_findings = [finding for finding in ordered if finding.rule == rule]
        if not rule_findings:
            continue
        stream.write(f"{rule}\n")
        for finding in rule_findings:
            stream.write(f"  {finding.severity.upper():<7} {finding.location()}  {finding.message}\n")
        stream.write("\n")
    errors = sum(1 for finding in ordered if finding.severity == ERROR)
    warnings = len(ordered) - errors
    status = "PASS" if errors == 0 else "FAIL"
    stream.write(f"Summary: {errors} error(s), {warnings} warning(s) — {status}\n")


def _build_json_payload(root: Path, findings: Sequence[Finding]) -> dict[str, object]:
    ordered = _sorted_findings(findings)
    errors = sum(1 for finding in ordered if finding.severity == ERROR)
    return {
        "root": str(root),
        "errors": errors,
        "warnings": len(ordered) - errors,
        "findings": [finding.as_dict() for finding in ordered],
    }


def _write_json_report(payload: dict[str, object], stream: TextIO) -> None:
    json.dump(payload, stream, indent=2, ensure_ascii=False)
    stream.write("\n")


def _default_root() -> Path:
    """Infer the repository root from this script's location."""
    return Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the checker and return the process exit code."""
    parser = argparse.ArgumentParser(
        description="Enforce the openJiuwen documentation governance rules.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes: 0 = all checks pass, 1 = violations found, 2 = usage or internal error.\n"
            "Warnings are printed but never fail the run."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="repository root to check (default: inferred from this script's location)",
    )
    parser.add_argument("--pr-base", help="target revision to compare with the checked-out PR head")
    parser.add_argument("--pr-title", default="", help="PR title for feature detection alongside commit subjects")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of the text report")
    parser.add_argument(
        "--skip",
        action="append",
        choices=RULE_NAMES,
        default=[],
        metavar="RULE",
        help="skip a rule (repeatable)",
    )
    args = parser.parse_args(argv)
    root = (args.root if args.root is not None else _default_root()).resolve()
    if not root.is_dir():
        logger.error("error: repository root does not exist or is not a directory: %s", root)
        return EXIT_USAGE
    try:
        findings = run_checks(root, disabled_rules=frozenset(args.skip), pr_base=args.pr_base, pr_title=args.pr_title)
    except Exception as exc:
        logger.error("internal error: %s", exc)
        return EXIT_USAGE
    if args.json:
        payload = _build_json_payload(root, findings)
        _write_json_report(payload, sys.stdout)
        return EXIT_VIOLATIONS if payload["errors"] else EXIT_OK
    _write_text_report(root, findings, sys.stdout)
    errors = sum(1 for finding in findings if finding.severity == ERROR)
    return EXIT_VIOLATIONS if errors else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
