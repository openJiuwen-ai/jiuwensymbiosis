# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""LogCapture / Sanitizer: shared by the runtime worker and the workbench conversation."""

from __future__ import annotations

import ast
import io
import logging
import random
import string
import sys

import pytest

from jiuwensymbiosis.runtime import log_capture
from jiuwensymbiosis.runtime.log_capture import MAX_TEXT, REDACTED, TRUNCATED, LogCapture, Sanitizer, truncate_text


def _record(msg: str, *, level: int = logging.INFO, exc_info=None) -> logging.LogRecord:
    return logging.LogRecord("jiuwensymbiosis.test", level, __file__, 1, msg, None, exc_info)


def test_a_secret_containing_another_is_fully_redacted():
    # A configured secret that contains another one (fake values: one is a prefix of the other).
    sanitize = Sanitizer({"model": {"api_key": "outer-inner-tail"}, "detector": {"token": "outer-inner"}})
    assert sanitize("key=outer-inner-tail") == "key=[redacted]"


@pytest.mark.parametrize(
    ("credentials", "text", "shown"),
    [
        (["sk-AAAA1111", "1111BBBB"], "key sk-AAAA1111BBBB", "key [redacted]"),
        (["1111BBBB", "sk-AAAA1111"], "key sk-AAAA1111BBBB, 1111BBBB", "key [redacted], [redacted]"),
        (["aXa"], "aXaXa or aXa|aXa", "[redacted] or [redacted]|[redacted]"),
        (["ab", "cd"], "abcd", "[redacted][redacted]"),
        (["ab", "cd", "aXa"], "abcd aXaXa", "[redacted][redacted] [redacted]"),
    ],
    ids=[
        "two overlapping",
        "two overlapping configured the other way",
        "one overlapping itself",
        "touching",
        "touching beside forms that can overlap",
    ],
)
def test_credentials_overlapping_in_the_text_leave_no_piece_of_either(credentials, text, shown):
    """Occurrences that overlap one another are replaced together by one marker; ones that only touch get one each.

    Replacing one credential at a time would leave the other's tail (``key [redacted]BBBB``) behind.
    """
    sanitize = Sanitizer({"keys": [{"token": credential} for credential in credentials]})
    assert sanitize(text) == shown


def _uncovered(text: str, forms) -> str:
    """The characters of ``text`` that no occurrence of any of ``forms`` covers, in order."""
    covered: set[int] = set()
    for form in forms:
        start = text.find(form)
        while start != -1:
            covered.update(range(start, start + len(form)))
            start = text.find(form, start + 1)
    return "".join(char for index, char in enumerate(text) if index not in covered)


def _tail(rng: random.Random, text: str) -> str:
    start = rng.randint(0, len(text))
    return text[start:]


def test_every_occurrence_of_every_credential_is_replaced_and_nothing_else():
    """Random credentials and texts made of them and their pieces, over characters no marker holds: taking the
    markers out leaves exactly the text no occurrence covers, no credential form is left, a bound cuts that
    result once, and sanitizing it again changes nothing."""
    rng = random.Random(3)
    for _trial in range(5000):
        credentials = ["".join(rng.choices("xyz1", k=rng.randint(1, 5))) for _ in range(rng.randint(1, 3))]
        config = {"keys": [{"token": credential} for credential in credentials]}
        sanitize, bound = Sanitizer(config, max_text=None), rng.randint(1, 30)
        pieces = [*credentials, *(_tail(rng, credential) for credential in credentials)]
        text = "".join(rng.choice([*pieces, "x", "y", "z", "1", " "]) for _ in range(rng.randint(0, 12)))

        shown = sanitize(text)

        assert sanitize.marker == REDACTED
        assert shown.replace(REDACTED, "") == _uncovered(text, sanitize.secrets), (credentials, text, shown)
        assert not [form for form in sanitize.secrets if form in shown], (credentials, text, shown)
        assert Sanitizer(config, max_text=bound)(text) == truncate_text(shown, bound, TRUNCATED)
        assert sanitize(shown) == shown


def _stretch_walks(monkeypatch) -> list:
    """The calls of the stretch walk from now on; a Sanitizer replacing one form after another makes none."""
    walk, calls = log_capture._replace_stretches, []

    def counted(*args):
        calls.append(args)
        return walk(*args)

    monkeypatch.setattr(log_capture, "_replace_stretches", counted)
    return calls


def _real_length_key() -> str:
    return "sk-" + "".join(random.Random(7).choices(string.ascii_letters + string.digits, k=40))


@pytest.mark.parametrize(
    ("credentials", "apart"),
    [
        ([_real_length_key()], True),
        (["1"], True),
        (["ab", "cd"], True),
        (["a" * length for length in range(1, 37)], False),
        (["aXa"], False),
        (["sk-AAAA1111", "1111BBBB"], False),
        (["ab", "]c"], False),
        (["x[redacted]y", "a-longer-credential-0001"], False),
    ],
    ids=[
        "a real-length key",
        "one character",
        "two apart",
        "nested",
        "overlapping itself",
        "overlapping",
        "marker",
        "marker inside a form",
    ],
)
def test_forms_whose_occurrences_never_overlap_are_replaced_one_after_another(monkeypatch, credentials, apart):
    """Then the C-level ``str.replace`` does it, in a time that does not grow with how often a short credential
    occurs. Not where forms nest or overlap, or where one can run into a marker written for another: ``]c`` read
    across ``[redacted]`` written for ``ab`` in ``abc`` would be replaced again."""
    walk = log_capture._replace_stretches
    walks = _stretch_walks(monkeypatch)
    sanitize = Sanitizer({"keys": [{"token": credential} for credential in credentials]}, max_text=None)
    text = " | ".join(credentials) + " abc"

    shown = sanitize(text)

    assert (not walks) is apart
    assert shown == walk(text, sanitize.secrets, sanitize.marker)


def test_a_form_that_can_run_into_a_marker_is_not_read_again_across_it():
    assert Sanitizer({"keys": [{"token": "ab"}, {"token": "]c"}]})("abc") == "[redacted]c"


def test_a_marker_written_in_for_one_form_is_not_read_again_as_a_form_holding_it():
    """``x[redacted]y`` holds the marker with text on both sides, so neither edge of the marker meets it; only the
    check for a form containing the marker sees that the marker written for the longer credential makes it."""
    longer = "a-longer-credential-0001"

    assert Sanitizer({"keys": [{"token": "x[redacted]y"}, {"token": longer}]})(f"x{longer}y") == "x[redacted]y"


def test_replacing_one_form_after_another_writes_what_the_stretch_walk_writes(monkeypatch):
    """Random credentials over characters the markers hold and others, and texts made of them, their pieces and the
    marker: where the Sanitizer replaces one form after another, it writes what the stretch walk writes. Both ways
    are taken many times."""
    walk = log_capture._replace_stretches
    walks = _stretch_walks(monkeypatch)
    rng = random.Random(5)
    taken = {True: 0, False: 0}
    for _trial in range(5000):
        credentials = ["".join(rng.choices("ab]c[x", k=rng.randint(1, 4))) for _ in range(rng.randint(1, 3))]
        sanitize = Sanitizer({"keys": [{"token": credential} for credential in credentials]}, max_text=None)
        pieces = [*credentials, *(_tail(rng, credential) for credential in credentials), sanitize.marker]
        text = "".join(rng.choice([*pieces, "a", "b", "]", "c", "x", " "]) for _ in range(rng.randint(0, 12)))
        walks.clear()

        shown = sanitize(text)

        taken[not walks] += 1
        assert shown == walk(text, sanitize.secrets, sanitize.marker), (credentials, text, shown)
    assert min(taken.values()) > 1000, taken


@pytest.mark.parametrize("placeholder", ["EMPTY", "empty", " Empty ", "", "  "])
def test_a_placeholder_credential_does_not_garble_text(placeholder):
    """ModelSpec's default api_key is "EMPTY"; a YAML leaves it "". Replacing such a value everywhere would only
    mangle ordinary text."""
    sanitize = Sanitizer({"model": {"api_key": placeholder}})
    text = f"the {placeholder} tray: EMPTY slot, none left, null reading"
    assert sanitize(text) == text
    assert sanitize({"api_key": placeholder}) == {"api_key": "[redacted]"}  # a credential field is hidden whole


@pytest.mark.parametrize("credential", ["none", "None", "null", " NULL "])
def test_a_credential_that_reads_like_an_unset_word_is_still_redacted(credential):
    """Only nothing and ModelSpec's ``EMPTY`` say no credential is set; a configured "none" may be a real one."""
    sanitize = Sanitizer({"detector": {"password": credential}})
    assert sanitize(f"password={credential.strip()};") == "password=[redacted];"


@pytest.mark.parametrize(
    "secrets",
    [
        ["red"],
        ["act"],
        ["ed"],
        ["["],
        ["]"],
        ["cat"],
        ["red", "["],
        ["red", "RED", "cat", "CAT"],
        ["red", "RED", "cat", "CAT", "!", "#"],  # every candidate taken, and the first fallback characters too
    ],
)
def test_no_marker_writes_a_credential_back(secrets):
    """The text that replaces a credential and the text that ends a cut are the Sanitizer's own: a fixed
    ``[redacted]`` would show "red", "act" or "ed" again, and ``…[truncated]`` would show "[" or "cat"."""
    sanitize = Sanitizer({"keys": [{"token": secret} for secret in secrets]}, max_text=60)
    text = " | ".join(f"said {secret} twice {secret}" for secret in secrets) + " and then " + "x" * 80

    shown = [sanitize(text), sanitize({"token": "anything"})["token"], sanitize(text.upper())]

    assert sanitize.marker in shown[0] and sanitize.marker == shown[1] and shown[0].endswith(sanitize.truncated)
    for item in shown:
        assert not [form for form in sanitize.secrets if form in item]


def test_normally_the_markers_are_the_documented_ones():
    sanitize = Sanitizer({"model": {"api_key": "s3cret"}}, max_text=10)
    assert (sanitize.marker, sanitize.truncated) == (REDACTED, TRUNCATED) == ("[redacted]", "…[truncated]")
    assert sanitize("key=s3cret and more") == "key=[redac…[truncated]"


def test_a_text_exactly_at_the_bound_is_kept_whole():
    sanitize = Sanitizer({}, max_text=10)
    assert sanitize("x" * 10) == "x" * 10
    assert sanitize("x" * 11) == "x" * 10 + sanitize.truncated


def test_cutting_a_cut_text_again_changes_nothing():
    """The runtime worker sanitizes each event, and an event may hold a text a Sanitizer has already cut."""
    sanitize = Sanitizer({"model": {"api_key": "s3cret"}})
    once = sanitize("x" * 20000 + " key=s3cret")
    assert sanitize(once) == once == truncate_text(once, MAX_TEXT) == "x" * MAX_TEXT + TRUNCATED


@pytest.mark.parametrize("credential", ["k", "Zq", "pw7", "Zq7x", "s3cr"])
def test_a_short_credential_is_redacted_like_any_other(credential):
    sanitize = Sanitizer({"model": {"api_key": "EMPTY"}, "detector": {"password": credential}})
    shown = sanitize({"msg": f"login with {credential}!", "error": [f"bad pass {credential}"]})
    assert shown == {"msg": "login with [redacted]!", "error": ["bad pass [redacted]"]}


@pytest.mark.parametrize(
    "credential", ["pass\\word", "tab\tbed", "nul\x00led", 'it\'s "quoted"', "it's", " padded-pw ", "\tp\\w "]
)
def test_a_credential_is_redacted_as_repr_writes_it_and_without_surrounding_whitespace(credential):
    """A tool result reaches an event through ``repr``, which escapes backslashes and control characters, and
    single quotes in a text that holds both kinds. A credential configured with whitespace around it is also
    found without it. What is left still reads back as the value with the credential replaced."""
    sanitize = Sanitizer({"detector": {"password": credential}}, max_text=None)
    core = credential.strip()
    said = {"log": f"login {credential} refused", "quote": f'he typed "{core}"'}

    assert ast.literal_eval(sanitize(repr(said))) == {
        "log": "login [redacted] refused",
        "quote": 'he typed "[redacted]"',
    }
    assert sanitize(f"key={core};") == "key=[redacted];"


def test_the_configuration_search_ends_for_cycles_and_shared_containers_and_is_bounded_in_depth():
    """A container met again no nearer the top is not searched again: a cycle ends, and so does a shared container
    met along 2**60 paths. Nesting far deeper than any configuration does not exhaust the interpreter's recursion,
    and a credential at a realistic depth is still found."""
    import threading

    shared = {"api_key": "shared-key"}
    config: dict = {"a": shared, "b": [shared, shared]}
    config["itself"] = config
    config["b"].append(config["b"])
    nested = config.setdefault("nested", {})
    for _ in range(30):
        nested = nested.setdefault("next", {})
    nested["token"] = "nested-key"
    deep = config.setdefault("deep", {})
    for _ in range(5 * sys.getrecursionlimit()):
        deep = deep.setdefault("next", {})
    level: dict = {}
    for _ in range(60):
        level = {"left": level, "right": level}
    config["paths"] = level
    built: list = []

    search = threading.Thread(target=lambda: built.append(Sanitizer(config)), daemon=True)
    search.start()
    search.join(30)

    assert built, "searching the configuration did not end"
    assert built[0]("shared-key and nested-key") == f"{REDACTED} and {REDACTED}"


def test_a_container_met_past_the_depth_bound_first_is_searched_again_where_it_is_met_nearer_the_top():
    """A shared container first met so deep that its credential lies past the depth bound, then met near the top, is
    searched again there, and its credential is found. Searching again only nearer the top still ends quickly: for a
    cycle through that container, and for a container shared along 2**60 paths that is itself met deep first."""
    import threading

    def under(value, lists: int):
        for _ in range(lists):
            value = [value]
        return value

    shared: dict = {"cfg": {"api_key": "deep-first-key"}}
    shared["cfg"]["loop"] = shared
    paths: dict = {"token": "dag-key"}
    for _ in range(60):
        paths = {"left": paths, "right": paths}
    config: dict = {
        "deep": under(shared, log_capture._CONFIG_DEPTH - 1),  # at the bound: its "cfg" mapping lies past it
        "dag": under(paths, 49),  # at depth 50: its credential 60 levels further down, past the bound
        "near": [shared, paths],
    }
    config["itself"] = config
    built: list = []

    search = threading.Thread(target=lambda: built.append(Sanitizer(config)), daemon=True)
    search.start()
    search.join(30)

    assert built, "searching the configuration did not end"
    assert built[0]("deep-first-key and dag-key") == f"{REDACTED} and {REDACTED}"


def test_records_are_sanitized_before_they_are_published_or_kept():
    published: list[dict] = []
    capture = LogCapture(published.append, Sanitizer({"api_key": "s3cret"}), tail_lines=2)
    for text in ("one s3cret", "two", "three"):
        capture.emit(_record(text))
    assert [item["msg"] for item in published] == ["one [redacted]", "two", "three"]
    assert capture.log_tail() == "INFO jiuwensymbiosis.test: two\nINFO jiuwensymbiosis.test: three"


def test_a_traceback_is_captured_with_the_message():
    published: list[dict] = []
    capture = LogCapture(published.append, Sanitizer({}))
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        capture.emit(_record("failed", level=logging.ERROR, exc_info=sys.exc_info()))
    assert published[0]["msg"].startswith("failed\nTraceback")
    assert "RuntimeError: boom" in published[0]["msg"]


def test_a_failing_sink_is_reported_once_without_the_record(capsys):
    """The record may hold unredacted text; a sink that keeps failing must not flood stderr."""

    def broken(_data):
        raise OSError("queue gone")

    capture = LogCapture(broken, Sanitizer({"api_key": "outer-inner-tail"}))
    for _ in range(3):
        capture.emit(_record("key outer-inner-tail"))  # never raises into the logging call

    err = capsys.readouterr().err
    assert err.count("could not be captured") == 1 and "OSError" in err
    assert "outer-inner-tail" not in err


def test_long_text_is_cut_with_a_marker_unless_unbounded():
    text = "x" * 20000 + " key=s3cret"
    assert Sanitizer({"api_key": "s3cret"})(text) == "x" * MAX_TEXT + TRUNCATED
    assert Sanitizer({"api_key": "s3cret"}, max_text=None)(text) == "x" * 20000 + " key=[redacted]"


@pytest.mark.parametrize("stderr", [None, "closed", "replaced"])
def test_a_capture_failure_with_no_usable_stderr_never_raises_into_logging(monkeypatch, stderr):
    """pythonw has no stderr; a daemon may have closed it or replaced it. The logging call must not fail."""
    if stderr == "closed":
        stderr = io.StringIO()
        stderr.close()
    elif stderr == "replaced":
        stderr = object()  # a stand-in without ``write``
    monkeypatch.setattr(sys, "stderr", stderr)

    def broken(_data):
        raise OSError("queue gone")

    LogCapture(broken, Sanitizer({})).emit(_record("still fine"))


def test_a_record_that_cannot_be_formatted_never_raises_into_logging(capsys):
    nested: list = []
    for _ in range(100_000):
        nested = [nested]
    capture = LogCapture(lambda _data: None, Sanitizer({}))
    record = logging.LogRecord("jiuwensymbiosis.test", logging.INFO, __file__, 1, "%s", (nested,), None)

    capture.emit(record)

    assert "could not be captured" in capsys.readouterr().err


def test_nothing_is_published_after_close():
    published: list[dict] = []
    capture = LogCapture(published.append, Sanitizer({}))
    capture.close()
    capture.emit(_record("late"))
    assert published == [] and capture.log_tail() == ""


def test_a_stderr_that_leads_back_into_logging_gets_one_report(monkeypatch):
    """A daemon may redirect stderr into logging: writing the report fails a capture again, and that must not
    write another report (nor recurse)."""
    written: list[str] = []

    def broken(_data):
        raise OSError("queue gone")

    capture = LogCapture(broken, Sanitizer({}))

    class IntoLogging:
        @staticmethod
        def write(text):
            capture.emit(_record("stderr: " + text))  # the redirect logs what it is given
            written.append(text)

    monkeypatch.setattr(sys, "stderr", IntoLogging())
    capture.emit(_record("first"))

    assert len(written) == 1 and "could not be captured" in written[0]


def test_a_report_that_could_not_be_written_is_made_by_a_later_failure(monkeypatch, capsys):
    def broken(_data):
        raise OSError("queue gone")

    capture = LogCapture(broken, Sanitizer({}))
    monkeypatch.setattr(sys, "stderr", None)
    capture.emit(_record("lost"))
    monkeypatch.undo()

    capture.emit(_record("reported"))

    assert capsys.readouterr().err.count("could not be captured") == 1


def test_a_host_that_silences_handler_errors_hears_nothing(monkeypatch, capsys):
    """``logging.raiseExceptions = False`` is how a production host asks handlers to keep their errors quiet."""

    def broken(_data):
        raise OSError("queue gone")

    monkeypatch.setattr(logging, "raiseExceptions", False)
    LogCapture(broken, Sanitizer({})).emit(_record("quiet"))

    assert capsys.readouterr().err == ""
