"""Process-owned runtimes and maintenance handles, beyond page lifetimes."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError
from jiuwensymbiosis.runtime import CleanupReport, Runtime
from jiuwensymbiosis_gui.workbench import operations


class AppHost:
    def __init__(self):
        self._runtimes = {}
        self._tools = []
        self._lock = threading.RLock()
        self._closing = False
        self.current_engine = None
        self._chat = None
        self._asset_provisioner = None

    @property
    def asset_provisioner(self):
        """All pages share asset jobs. These jobs do not hold a hardware lease."""
        with self._lock:
            if self._closing:
                raise RuntimeError("application is closing")
            if self._asset_provisioner is None:
                from jiuwensymbiosis.simulators.assets import AssetProvisioner

                self._asset_provisioner = AssetProvisioner()
            return self._asset_provisioner

    def runtime(self, workspace):
        key = str(Path(workspace).expanduser().resolve())
        with self._lock:
            if key not in self._runtimes:
                if self._closing:
                    raise RuntimeError("application is closing")
                self._runtimes[key] = Runtime(key)
            return self._runtimes[key]

    def _prune_tools(self):
        # Called under the host lock; tools publish their own disposal boundary.
        self._tools[:] = [tool for tool in self._tools if not tool.can_dispose()]

    def start_tool(self, tool, start=None):
        """Own and start a tool atomically with respect to close and collection."""
        with self._lock:
            if self._closing:
                raise RuntimeError("application is closing")
            self._prune_tools()
            if tool not in self._tools:
                self._tools.append(tool)
            try:
                (start or tool.start)()
            finally:
                self._prune_tools()

    def start_chat(self, engine, start=None):
        """Own the workbench conversation like any tool, and keep it findable from every page.

        A page reload or a dropped browser connection does not end it; quitting does (``close``). It becomes the
        host's conversation under the lock it is started under, so no reader sees it owned but not yet as the
        conversation, which takes its lease later on its own thread.
        """
        with self._lock:
            self.start_tool(engine, start)
            self._chat = engine

    @property
    def chat(self):
        """The conversation this process owns, until it has released the hardware; otherwise None."""
        with self._lock:
            engine = self._chat
            if engine is not None and engine.can_dispose():
                self._chat = None
                return None
            return engine

    def is_busy(self):
        """Whether this process holds hardware: closing, a tool it owns, or a Runtime lease of this process.

        Only this process counts. Another process's lease (the command line, another workbench) is the
        Runtime admission's to refuse, per device, when this process asks for that device.
        """
        return self.busy_besides(None)

    def busy_besides(self, tool):
        """Busy for a reason other than ``tool`` itself: another tool, another lease, or closing.

        ``tool`` may expose ``operation_id`` (the Runtime lease it holds); that lease is not counted.
        """
        with self._lock:
            self._prune_tools()
            if self._closing or any(other is not tool for other in self._tools):
                return True
        return bool(self.operations(besides=tool))

    def operations(self, besides=None):
        """Records of the leases this process holds, one per operation, except the lease ``besides`` holds.

        Each names its ``operation`` and ``state``. A lease is this process's when one of the host's Runtimes
        holds it (``ResourceManager.held_operation_ids``), never because its record names this process's pid:
        a record an earlier process with the same pid left behind is another holder's, which the Runtime
        admission refuses per device. No owner is probed.
        """
        with self._lock:
            runtimes = list(self._runtimes.values())
        held = set().union(*(runtime.resources.held_operation_ids() for runtime in runtimes))
        held.discard(getattr(besides, "operation_id", None))
        records = []
        for record in (record for runtime in runtimes for record in runtime.resources.records()):
            if record.get("operation_id") in held:
                held.discard(record.get("operation_id"))  # one record per operation
                records.append(record)
        return records

    @property
    def is_closing(self):
        return self._closing

    def drain_asset_jobs(self, timeout=2.0):
        """Allow an interactive quit to be retried before shutting down runtimes irreversibly."""
        with self._lock:
            assets = self._asset_provisioner
        if assets is None or not assets.is_running():
            return True
        assets.cancel()
        return assets.wait(timeout)["status"] != "running"

    def close(self, timeout=2.0):
        with self._lock:
            self._closing = True
            self._prune_tools()
            tools = list(self._tools)
            assets = self._asset_provisioner
            runtimes = list(self._runtimes.values())
        deadline = time.monotonic() + timeout
        errors = []
        if assets is not None:
            assets.close(timeout=0)
        for tool in tools:
            try:
                tool.stop()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        for runtime in runtimes:
            runtime.close(timeout=0)
        for tool in tools:
            try:
                tool.join(max(0, deadline - time.monotonic()))
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        results = [runtime.close(timeout=max(0, deadline - time.monotonic())) for runtime in runtimes]
        assets_closed = assets is None or assets.close(timeout=max(0, deadline - time.monotonic()))
        with self._lock:
            self._prune_tools()
            tools_disposed = not self._tools
        hardware_closed = not errors and all(item["closed"] for item in results) and tools_disposed
        return {
            "closed": hardware_closed and assets_closed,
            "assets_closed": assets_closed,
            "hardware_closed": hardware_closed,
            "runtimes": results,
            "errors": errors,
        }

    def return_to(self, runtime, binding, joints, emit):
        """Existing return-to-start workflow, owned by this host as maintenance."""
        operation = ReturnToStart(runtime, binding, joints, emit)
        self.start_tool(operation)
        return operation


class ReturnToStart:
    def __init__(self, runtime, binding, joints, emit):
        self.runtime, self.binding, self.joints, self.emit = runtime, binding, list(joints), emit
        self._thread = None
        self._lease = None

    def start(self):
        self._lease = self.runtime.acquire_maintenance(self.binding, operations.RETURN_TO_START, stop=self.stop)
        self._thread = threading.Thread(target=self._run, name="jiuwen-return", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self.runtime.finish_maintenance(self._lease, CleanupReport())
            raise

    def _run(self):
        session = None
        outcome = {"ok": False}
        self.emit("pose_return_started", {"joints": self.joints})
        report = CleanupReport()
        errors = ()
        try:
            session = self.binding.build_session()
            with session:
                # Maintenance return: driver checks apply, with no SafetyRail
                # precheck. A previously observed endpoint does not prove the
                # return path is clear; the workbench asks the operator first.
                session.env.low_level.move_joint_blocking(self.joints)
            outcome = {"ok": True}
        except Exception as exc:
            outcome = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if isinstance(exc, HardwareCleanupError):
                errors = (str(exc),)
        finally:
            if session is not None:
                try:
                    session.disconnect()
                    report = session.cleanup_report()
                except Exception as exc:
                    errors += (f"{type(exc).__name__}: {exc}",)
            report = CleanupReport(report.pending_work, report.errors + errors, report.connected)
            released = self.runtime.finish_maintenance(self._lease, report)
            if not released:
                outcome = {"ok": False, "error": "硬件释放未确认，请检查占用记录。"}
            self.emit("pose_return_finished", outcome)

    @staticmethod
    def stop():
        # This existing driver call has no safe interrupt contract. Keep its
        # lease until it returns and disconnect is confirmed.
        return None

    def is_running(self):
        return bool(self._thread and self._thread.is_alive())

    def can_dispose(self):
        """Host ownership ends only after worker exit and confirmed release."""
        return not self.is_running() and (self._lease is None or self._lease.released)

    def join(self, timeout=None):
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join(timeout)
