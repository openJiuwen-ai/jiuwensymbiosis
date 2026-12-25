# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Task-local action facts shared by callbacks, executors and their copied contexts."""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from threading import Lock
from typing import Literal

from jiuwensymbiosis.api.receipts import ActionResult, CallStatus, interpret_action

_Phase = Literal["immediate", "settled"]


@dataclass(frozen=True, slots=True)
class Confirmation:
    phase: _Phase
    value: bool | None
    checked_at: float
    sampled_at: float | None


@dataclass(frozen=True, slots=True)
class Receipt:
    result: ActionResult
    confirmations: tuple[Confirmation, ...]
    completed_at: float | None
    invalidates_state: bool
    affected_effector: str | None


class ReceiptLog:
    """One slot per invocation, ordered by reservation, never by completion."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self._lock = Lock()
        self._entries: dict[int, Receipt] = {}
        self._recorded: set[int] = set()
        self._frozen: tuple[Receipt, ...] | None = None

    def reserve(self, action: str) -> int:
        with self._lock:
            call_id = len(self._entries) + 1
            if self._frozen is not None:
                return call_id
            result = interpret_action(action, {}, None, status="interrupted", run_id=self.run_id, call_id=call_id)
            self._entries[call_id] = Receipt(result, (), None, False, None)
            return call_id

    def recorded(self, call_id: int) -> bool:
        with self._lock:
            return call_id in self._recorded

    def record(self, result: ActionResult) -> None:
        call_id = result.call_id
        if call_id is None or result.run_id != self.run_id:
            return
        with self._lock:
            if self._frozen is not None or call_id in self._recorded:
                return
            entry = self._entries[call_id]
            if entry.confirmations:
                result = replace(result, grasp_confirmed=entry.confirmations[-1].value)
            self._entries[call_id] = replace(entry, result=result)
            self._recorded.add(call_id)

    def confirm(self, call_id: int, sample: Confirmation) -> None:
        with self._lock:
            if self._frozen is None:
                entry = self._entries[call_id]
                result = replace(entry.result, grasp_confirmed=sample.value)
                self._entries[call_id] = replace(entry, result=result, confirmations=(*entry.confirmations, sample))

    def invalidate(self, call_id: int, *, effector: str | None = None) -> None:
        with self._lock:
            if self._frozen is None:
                entry = self._entries[call_id]
                if entry.invalidates_state and entry.affected_effector != effector:
                    effector = None
                self._entries[call_id] = replace(entry, invalidates_state=True, affected_effector=effector)

    def complete(self, call_id: int, *, at: float) -> None:
        with self._lock:
            if self._frozen is None:
                entry = self._entries[call_id]
                if entry.completed_at is None:
                    self._entries[call_id] = replace(entry, completed_at=at)

    def lost(self, call_id: int | None) -> None:
        """A bookkeeping failure must not permit reuse of an earlier measurement."""
        with self._lock:
            if self._frozen is not None:
                return
            if call_id is not None and call_id in self._entries:
                entry = self._entries[call_id]
                self._entries[call_id] = replace(entry, invalidates_state=True, affected_effector=None)
            else:
                # Even a failed reservation leaves a barrier for all earlier samples.
                key = len(self._entries) + 1
                missing = replace(_MISSING, run_id=self.run_id, call_id=key)
                self._entries[key] = Receipt(missing, (), None, True, None)

    def freeze(self) -> tuple[Receipt, ...]:
        with self._lock:
            if self._frozen is None:
                self._frozen = tuple(
                    entry if n in self._recorded else replace(entry, invalidates_state=True, affected_effector=None)
                    for n, entry in self._entries.items()
                )
            return self._frozen


_MISSING = interpret_action("unknown", {}, None, status="interrupted", reason="receipt_lost")
_active: ContextVar[ReceiptLog | None] = ContextVar("receipt_log", default=None)


def current_log() -> ReceiptLog | None:
    return _active.get()


@contextmanager
def bind_log(log: ReceiptLog | None) -> Iterator[None]:
    """Borrow a caller's log inside a reused event loop without taking ownership."""
    token = _active.set(log)
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def receipt_scope(run_id: str) -> Iterator[ReceiptLog]:
    log = ReceiptLog(run_id)
    with bind_log(log):
        try:
            yield log
        finally:
            log.freeze()


# Recording is observational. A broken recorder cannot fail an action or change recovery.
@contextmanager
def _writing(log: ReceiptLog, call_id: int | None = None) -> Iterator[None]:
    try:
        yield
    except Exception:
        log.lost(call_id)


def reserve_call(action: str) -> int | None:
    log = current_log()
    if log is not None:
        with _writing(log):
            return log.reserve(action)
    return None


def is_recorded(call_id: int | None) -> bool:
    log = current_log()
    if call_id is not None and log is not None:
        with _writing(log, call_id):
            return log.recorded(call_id)
    return False


def save_result(call_id: int | None, result: ActionResult) -> None:
    log = current_log()
    if call_id is not None and log is not None:
        with _writing(log, call_id):
            log.record(replace(result, run_id=log.run_id, call_id=call_id))


def record_call(
    call_id: int | None,
    action: str,
    params: Mapping[str, object],
    result: object,
    *,
    status: CallStatus = "returned",
    reason: str | None = None,
    dispatched: bool | None = None,
    grasp_confirmed: bool | None = None,
) -> None:
    log = current_log()
    if call_id is not None and log is not None:
        with _writing(log, call_id):
            log.record(
                interpret_action(
                    action,
                    params,
                    result,
                    status=status,
                    reason=reason,
                    dispatched=dispatched,
                    grasp_confirmed=grasp_confirmed,
                    run_id=log.run_id,
                    call_id=call_id,
                )
            )


def confirm_call(call_id: int | None, phase: _Phase, value: bool | None, *, sampled_at: float | None = None) -> None:
    log = current_log()
    if call_id is not None and log is not None:
        with _writing(log, call_id):
            log.confirm(call_id, Confirmation(phase, value, time.monotonic(), sampled_at))


def invalidate_call(call_id: int | None, *, effector: str | None = None) -> None:
    log = current_log()
    if call_id is not None and log is not None:
        with _writing(log, call_id):
            log.invalidate(call_id, effector=effector)


def complete_call(call_id: int | None) -> None:
    log = current_log()
    if call_id is not None and log is not None:
        with _writing(log, call_id):
            log.complete(call_id, at=time.monotonic())
