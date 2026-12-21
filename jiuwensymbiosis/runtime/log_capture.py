# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Log capture shared by Runtime hosts: credentials redacted, records published, a bounded tail kept.

The runtime worker publishes captured records as job events; the workbench conversation
publishes them to its page. Both must redact the configured credentials the same way and
keep the same tail for failure diagnosis, so the capture lives here once.
"""

from __future__ import annotations

import itertools
import logging
import math
import sys
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

__all__ = [
    "MAX_TEXT",
    "PLACEHOLDER_SECRETS",
    "REDACTED",
    "TRUNCATED",
    "LogCapture",
    "Sanitizer",
    "truncate_text",
]

_PRIVATE_KEYS = {"api_key", "password", "secret", "token", "access_token", "authorization"}

# Configured values that say no credential is set, compared case-insensitively and without surrounding
# whitespace: nothing at all (a YAML ``api_key: ""``, whitespace only) and ``EMPTY``, ModelSpec's default
# api_key. Replacing one of them wherever it occurs would only garble ordinary text. Every other configured
# value is searched for in text, however short, including words such as "none" or "null".
PLACEHOLDER_SECRETS = frozenset({"", "empty"})

# Default bound on one text value.
MAX_TEXT = 16000

# How deep ``config``'s mappings and lists are searched for credentials: far deeper than a configuration nests,
# far below the interpreter's recursion limit.
_CONFIG_DEPTH = 100

# What replaces a credential and what ends a text cut to its bound, normally. A Sanitizer uses the first of
# its candidates that holds none of its credential forms (``Sanitizer.marker`` / ``Sanitizer.truncated``):
# a marker that held one would put that credential back into the text it was redacted from.
REDACTED = "[redacted]"
TRUNCATED = "…[truncated]"
_REDACTED_CANDIDATES = (REDACTED, "<redacted>", "[REDACTED]")
_TRUNCATED_CANDIDATES = (TRUNCATED, "…<truncated>", "…[TRUNCATED]")


class Sanitizer:
    """Bounded JSON facts with configured credentials removed before persistence.

    A field named like a credential (``api_key``, ``token``, ...) is redacted whole, whatever it holds. The
    string values such fields hold in ``config`` (its mappings and lists, searched 100 levels deep; a container
    met again, shared or in a cycle, is searched again only where it is nearer the top) are replaced wherever
    they occur in text, however short, except a placeholder (:data:`PLACEHOLDER_SECRETS`): as configured,
    without surrounding whitespace, and as ``repr()`` writes either (``secrets`` holds every such form). Both
    replacements write ``marker``, normally :data:`REDACTED`. The text is redacted before it is cut: a text
    longer than ``max_text`` characters keeps its first ``max_text`` characters followed by ``truncated``,
    normally :data:`TRUNCATED`, so a reader can tell it was cut (:func:`truncate_text`; cutting it again changes
    nothing); ``max_text=None`` only redacts.
    Neither marker contains a credential form: each is the first candidate that holds none, else a run of
    a character no credential contains.

    What is redacted: mappings and sequences are walked (12 levels deep, 1000 items each) and the text they hold
    is redacted, that is each string value and the ``repr()`` of every other value except ``None``, booleans,
    integers and finite floats. Mapping keys are kept as ``str(key)``, unredacted and uncut; a key named like a
    credential has its whole value replaced with ``marker``.

    What holds of each redacted text: every occurrence of a credential form in it is replaced, overlapping ones
    included (the stretch that occurrences overlapping one another cover becomes one marker), and a form can
    occur in the output only across the edge of a marker, the text beside it and the marker's own characters
    spelling it together; only a credential that contains a marker character can do that. Sanitizing the
    output again changes nothing, except where such a form occurs.
    """

    def __init__(self, config, *, max_text: int | None = MAX_TEXT):
        self.max_text = max_text
        self.secrets: set[str] = set()
        # The smallest depth each container was searched at. One met again nearer the top is searched again, since
        # more of it is within the depth bound there; met again no nearer, it is skipped. So a cycle ends, and a
        # container is searched at most once per depth however many paths share it.
        searched: dict[int, int] = {}

        def collect(value, depth):
            if not isinstance(value, (dict, list)) or depth > _CONFIG_DEPTH:
                return
            if searched.get(id(value), depth + 1) <= depth:
                return
            searched[id(value)] = depth
            if isinstance(value, list):
                for item in value:
                    collect(item, depth + 1)
                return
            for key, item in value.items():
                if str(key).lower() in _PRIVATE_KEYS and isinstance(item, str):
                    if item.strip().lower() not in PLACEHOLDER_SECRETS:
                        self.secrets.update(_written_forms(item))
                else:
                    collect(item, depth + 1)

        collect(config, 0)
        fill = _absent_characters(self.secrets)
        self.marker = _first_free(_REDACTED_CANDIDATES, self.secrets) or next(fill) * 3
        self.truncated = _first_free(_TRUNCATED_CANDIDATES, self.secrets) or next(fill) * 3
        # Decided once: where no two occurrences can overlap (see ``_apart``), replacing one form after another
        # writes the same text as replacing stretches, at C speed however often a short credential occurs.
        forms = sorted((form for form in self.secrets if form), key=len, reverse=True)
        self._forms_apart = forms if _apart(forms, self.marker) else None

    def __call__(self, value, depth=0):
        if depth > 12:
            return "[depth limit]"
        if isinstance(value, dict):
            return {
                str(k): self.marker if str(k).lower() in _PRIVATE_KEYS else self(v, depth + 1)
                for k, v in list(value.items())[:1000]
            }
        if isinstance(value, (list, tuple)):
            return [self(v, depth + 1) for v in value[:1000]]
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
        text = self._redact(value if isinstance(value, str) else repr(value))
        return text if self.max_text is None else truncate_text(text, self.max_text, self.truncated)

    def _redact(self, text: str) -> str:
        """``text`` with every stretch the credential forms' occurrences cover written as one ``marker``."""
        if self._forms_apart is None:
            return _replace_stretches(text, self.secrets, self.marker)
        for form in self._forms_apart:  # longest first; the order does not matter where no two occurrences overlap
            text = text.replace(form, self.marker)
        return text


def truncate_text(text: str, limit: int, marker: str = TRUNCATED) -> str:
    """``text`` if it has at most ``limit`` characters, else its first ``limit`` characters and ``marker``.

    Cutting the result again with the same ``limit`` and ``marker`` returns it unchanged.
    """
    if len(text) <= limit:
        return text
    head = text[:limit]
    return head + marker


def _replace_stretches(text: str, forms: set[str], marker: str) -> str:
    """``text`` with each stretch its occurrences of ``forms`` cover written as one ``marker``.

    Every occurrence counts, an overlapping one too, so neither a credential containing another nor two
    credentials overlapping in the text leave a piece of either behind. Occurrences that overlap one another
    share a stretch; ones that only touch get a marker each.
    """
    spans: list[tuple[int, int]] = []
    for form in forms:
        if form:
            spans.extend((start, start + len(form)) for start in _occurrences(text, form))
    spans.sort()
    stretches: list[list[int]] = []
    for start, end in spans:
        if stretches and start < stretches[-1][1]:
            stretches[-1][1] = max(stretches[-1][1], end)
        else:
            stretches.append([start, end])
    pieces: list[str] = []
    kept = 0  # where the text not yet written out starts
    for start, end in stretches:
        pieces += [text[kept:start], marker]
        kept = end
    pieces.append(text[kept:])
    return "".join(pieces)


def _apart(forms: list[str], marker: str) -> bool:
    """Whether occurrences of ``forms`` never overlap in any text, and none can run into a ``marker`` written in.

    Then every stretch is one occurrence, and replacing the forms one after another with ``marker`` gives what
    :func:`_replace_stretches` gives: no replacement cuts into an occurrence of another form, and none makes
    one, since a form can occur across a marker only by overlapping it. Two occurrences overlap where one form
    contains another, or where a proper suffix of one is a proper prefix of another, a form and itself included.
    """
    return not any(_may_overlap(a, b) for a in [*forms, marker] for b in forms) and not any(
        _may_overlap(form, marker) for form in forms
    )


def _may_overlap(first: str, second: str) -> bool:
    """Whether an occurrence of ``second`` can start inside an occurrence of ``first``, other than being it."""
    start = first.find(second[0], 1 if first == second else 0)  # a form at the same place is that occurrence
    while start != -1:
        if first.startswith(second, start) or second.startswith(first[start:]):
            return True
        start = first.find(second[0], start + 1)
    return False


def _occurrences(text: str, form: str) -> Iterator[int]:
    """Every index where ``form`` starts in ``text``, overlapping occurrences included."""
    start = text.find(form)
    while start != -1:
        yield start
        start = text.find(form, start + 1)


def _first_free(candidates: tuple[str, ...], secrets: set[str]) -> str | None:
    """The first candidate that contains no credential form; ``None`` if each contains one."""
    return next((candidate for candidate in candidates if not any(secret in candidate for secret in secrets)), None)


def _absent_characters(secrets: set[str]) -> Iterator[str]:
    """Visible characters that occur in no credential form, in a fixed order; a run of one contains none.

    Quotes and the backslash are left out so a marker reads the same through ``repr``. The forms are finitely
    many, so the supply never ends.
    """
    unusable = set().union(*secrets, "\"'\\")
    for code in itertools.count(0x21):
        char = chr(code)
        if char not in unusable and char.isprintable() and not char.isspace():
            yield char


def _written_forms(secret: str) -> set[str]:
    """``secret`` and its core without surrounding whitespace, each as it is and as ``repr()`` writes it.

    ``repr`` escapes backslashes and unprintable characters, and a single quote as well when the text around it
    also holds a double quote. A fact that shows a value through ``repr`` (a tool result, an object) writes a
    credential in one of these forms.
    """
    forms = set()
    for text in {secret, secret.strip()}:
        forms |= {text, repr(text + "'\"")[1:-4]}  # quoted with ' (the text holds both): a ' is escaped
        if '"' not in text:
            forms.add(repr(text + "'")[1:-2])  # quoted with ": a ' is not escaped
    return forms


class LogCapture(logging.Handler):
    """Capture records for one host: sanitize each, publish it, and keep a bounded text tail.

    ``publish`` receives ``{"level", "name", "msg"}`` after sanitizing. A failure while capturing
    goes to :meth:`handleError`, which reports it once on stderr without the record (the record
    may hold the unredacted text) and never re-enters logging, which would recurse.
    """

    def __init__(
        self,
        publish: Callable[[dict[str, Any]], None],
        sanitize: Sanitizer,
        *,
        level: int = logging.INFO,
        tail_lines: int = 400,
    ) -> None:
        super().__init__(level)
        self._publish = publish
        self._sanitize = sanitize
        self.tail: deque[str] = deque(maxlen=tail_lines)
        self._accepting = True
        self._failure_reported = False

    def emit(self, record: logging.LogRecord) -> None:
        if not self._accepting:
            return
        try:
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + "".join(traceback.format_exception(*record.exc_info)).rstrip()
            data = self._sanitize({"level": record.levelname, "name": record.name, "msg": message})
            self.tail.append(f"{data['level']} {data['name']}: {data['msg']}")
            self._publish(data)
        except Exception:  # reported once by handleError, never through logging itself
            self.handleError(record)

    def handleError(self, record: logging.LogRecord) -> None:
        """Report the first capture failure as one line on stderr; never the record, never a raise.

        The base implementation prints the record's message and arguments (unredacted) with a full
        traceback for every failing record, and re-raises a RecursionError met while doing so. The
        report counts as made while it is written, so a stderr that leads back into logging (a daemon
        redirecting it there) does not report again. With no usable stderr (missing, closed or broken)
        the failure stays unreported instead of raising into the logging call, and a later failure
        tries again.
        """
        del record
        if self._failure_reported or not logging.raiseExceptions:
            return
        error = sys.exc_info()[0]
        name = error.__name__ if error is not None else "error"
        line = f"{type(self).__name__}: a log record could not be captured ({name}); later ones are silent\n"
        self._failure_reported = True
        if not _write_stderr(line):
            self._failure_reported = False

    def log_tail(self) -> str:
        """Recent records as text, for failure diagnosis."""
        return "\n".join(self.tail)

    def close(self) -> None:
        # A logging call may already hold a reference when its logger detaches us.
        # Serialize with emit() and reject that late call after close.
        self.acquire()
        try:
            self._accepting = False
        finally:
            self.release()
        super().close()


def _write_stderr(text: str) -> bool:
    """Write ``text`` to stderr if there is a usable one; whether it was written."""
    stream = sys.stderr
    if stream is None:  # pythonw, or a daemon that closed its standard streams
        return False
    try:
        stream.write(text)
        written = True
    except Exception:  # a broken pipe, a closed stream, or a replacement that cannot be written to
        written = False
    return written
