"""Trusted application policy extension; requests cannot select or replace it.

Protocol success requires verified response evidence; observations cannot manufacture it.
Extensions receive detached context data and must not issue hardware commands.
"""

from __future__ import annotations

from typing import Any


class ExecutionPolicy:
    @staticmethod
    def check_request(context: dict[str, Any]) -> None:
        """Apply additional server-owned scope restrictions before accepting work."""

    @staticmethod
    def before_dispatch(context: dict[str, Any]) -> None:
        """Recheck additional restrictions against the latest device observation."""

    @staticmethod
    def completion(context: dict[str, Any], update: dict[str, Any], verified: bool) -> bool:
        """Apply an additional completion restriction; missing protocol evidence cannot be promoted."""
        return verified
