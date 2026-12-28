# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Keep the shared project instructions small and their local links usable."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

_AGENTS = Path(__file__).resolve().parents[2] / "AGENTS.md"
_MAX_BYTES = 12 * 1024
# Inline destinations may be angle-bracketed or contain a parenthesized path component.
_INLINE_LINK = re.compile(r'\[[^\]\n]*\]\(\s*(<[^>\n]+>|(?:[^\s()]|\([^()\n]*\))+)(?:\s+"[^"\n]*")?\s*\)')


def test_agents_md_size_budget():
    size = _AGENTS.stat().st_size
    assert size <= _MAX_BYTES, f"AGENTS.md is {size} bytes, exceeding {_MAX_BYTES} bytes by {size - _MAX_BYTES} bytes"


def test_agents_md_local_links_exist():
    checked = 0
    missing = []
    for target in _INLINE_LINK.findall(_AGENTS.read_text(encoding="utf-8")):
        url = urlsplit(target.strip("<>"))
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            continue
        checked += 1
        if not (_AGENTS.parent / unquote(url.path)).exists():
            missing.append(target)
    assert checked > 0, "No relative links matched in AGENTS.md"
    assert not missing, f"Broken relative links in AGENTS.md: {missing}"
