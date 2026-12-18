"""Wire-compatible tool results shared by the dispatcher and its observers."""

from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter

_BOOL = TypeAdapter(bool)


def _coerce_bool(value: Any) -> bool:
    return _BOOL.validate_python(value)


@dataclass
class ToolOutput:
    success: bool
    data: Any = None
    error: str | None = None
    extracted_content: str | None = None
    include_extracted_content_only_once: bool = False
    long_term_memory: str | None = None

    def __post_init__(self) -> None:
        self.success = _coerce_bool(self.success)
        self.include_extracted_content_only_once = _coerce_bool(self.include_extracted_content_only_once)

    def to_dict(self) -> dict[str, Any]:
        # Do not deepcopy driver objects, arrays, etc. while reporting a result.
        fields = vars(self).copy()
        if self.error is None:
            fields.pop("error")
        return fields

    model_dump = to_dict
    to_wire = to_dict


def unwrap_tool_output(raw: Any) -> ToolOutput | None:
    """Normalize an envelope. A free-standing error field is not a failure signal."""
    if isinstance(raw, ToolOutput) or raw is None:
        return raw
    get = raw.get if isinstance(raw, dict) else lambda key, default=None: getattr(raw, key, default)
    success = get("success", get("ok"))
    if success is None:
        return None
    once = get("include_extracted_content_only_once")
    try:
        return ToolOutput(
            success=success,
            data=get("data"),
            error=get("error"),
            extracted_content=get("extracted_content"),
            include_extracted_content_only_once=False if once is None else once,
            long_term_memory=get("long_term_memory"),
        )
    except ValueError:
        # Extension tools may use "ok" for a non-boolean domain status.
        # No recognized envelope means no evidence for physical recovery.
        return None
