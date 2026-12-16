"""Asynchronous Qt worker runner wrapping native `SLMSimulator` progress and cancellation."""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import sys
import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from ..scanner import ScanCancelledError

_WINDOWS_PARALLEL_CONFIGURED = False
_CREATE_NO_WINDOW = 0x08000000


class _NoWindowWinapiProxy:
    """Module proxy adding CREATE_NO_WINDOW to `_winapi.CreateProcess` calls from GUI processes."""

    def __init__(self, winapi_mod: Any) -> None:
        self._mod = winapi_mod

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mod, name)

    def CreateProcess(  # noqa: N802
        self,
        application_name: Any,
        command_line: Any,
        proc_attrs: Any,
        thread_attrs: Any,
        inherit_handles: bool,
        creation_flags: int,
        env_mapping: Any,
        current_directory: Any,
        startup_info: Any,
    ) -> Any:
        return self._mod.CreateProcess(
            application_name,
            command_line,
            proc_attrs,
            thread_attrs,
            inherit_handles,
            int(creation_flags) | _CREATE_NO_WINDOW,
            env_mapping,
            current_directory,
            startup_info,
        )


def configure_windows_gui_parallel() -> None:
    """Ensure `joblib`/`loky` multi-process workers run reliably and silently under `pythonw.exe`.

    Under Windows `pythonw.exe`, `sys.executable` points to `pythonw.exe` and `sys.stdout`/
    `sys.stderr` can be `None`; spawning `pythonw.exe` worker subprocesses causes `loky` workers
    to terminate (`TerminatedWorkerError`). Routing `loky` and `multiprocessing` to the sibling
    `python.exe` with `CREATE_NO_WINDOW` restores full multi-core parallelism without console popups.
    """
    global _WINDOWS_PARALLEL_CONFIGURED
    if _WINDOWS_PARALLEL_CONFIGURED or sys.platform != "win32":
        return
    _WINDOWS_PARALLEL_CONFIGURED = True

    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    exe_path = Path(sys.executable)
    if exe_path.name.lower() != "pythonw.exe":
        return

    python_exe = exe_path.with_name("python.exe")
    if not python_exe.is_file():
        return

    py_str = str(python_exe)
    try:
        multiprocessing.set_executable(py_str)
    except Exception:
        pass

    try:
        from joblib.externals.loky.backend import (  # type: ignore[import-untyped]
            popen_loky_win32,
            resource_tracker,
            spawn as loky_spawn,
        )

        loky_spawn._python_exe = py_str
        if hasattr(popen_loky_win32, "_winapi") and not isinstance(
            popen_loky_win32._winapi, _NoWindowWinapiProxy
        ):
            popen_loky_win32._winapi = _NoWindowWinapiProxy(popen_loky_win32._winapi)
        if hasattr(resource_tracker, "_winapi") and not isinstance(
            resource_tracker._winapi, _NoWindowWinapiProxy
        ):
            resource_tracker._winapi = _NoWindowWinapiProxy(resource_tracker._winapi)
    except Exception:
        pass


class WorkerSignals(QObject):
    """Qt signals emitted by background simulation tasks."""

    progress = Signal(int, int, str)
    partial = Signal(object)
    finished = Signal(object)
    error = Signal(str)
    cancelled = Signal()


class SimulationTask(QRunnable):
    """QRunnable executing a simulation callable with cooperative cancellation."""

    def __init__(
        self,
        task_id: str,
        fn: Callable[..., Any],
        on_done: Callable[[str], None] | None = None,
        *,
        pass_partial: bool = False,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.task_id = task_id
        self._fn = fn
        self._on_done = on_done
        self._pass_partial = pass_partial
        self.cancel_event = threading.Event()
        self.signals = WorkerSignals()

    def cancel(self) -> None:
        self.cancel_event.set()

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def _emit_progress(self, completed: int, total: int, message: str) -> None:
        self.signals.progress.emit(int(completed), int(total), str(message))

    def _emit_partial(self, payload: object) -> None:
        self.signals.partial.emit(payload)

    def run(self) -> None:
        try:
            if self.cancel_event.is_set():
                self.signals.cancelled.emit()
                return
            if self._pass_partial:
                result = self._fn(
                    self._emit_progress, self.cancel_event.is_set, self._emit_partial
                )
            else:
                result = self._fn(self._emit_progress, self.cancel_event.is_set)
            if self.cancel_event.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.finished.emit(result)
        except ScanCancelledError:
            self.signals.cancelled.emit()
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        finally:
            if self._on_done is not None:
                self._on_done(self.task_id)


class WorkerManager(QObject):
    """Tracks active `SimulationTask`s on a `QThreadPool` and provides clean cancellation."""

    task_started = Signal(str, str)
    task_progress = Signal(str, int, int, str)
    task_partial = Signal(str, object)
    task_finished = Signal(str, object)
    task_error = Signal(str, str)
    task_cancelled = Signal(str)
    busy_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        configure_windows_gui_parallel()
        self._pool = QThreadPool(self)
        self._tasks: dict[str, SimulationTask] = {}
        self._retired: list[SimulationTask] = []
        self._counter = 0

    @property
    def is_busy(self) -> bool:
        return len(self._tasks) > 0

    def submit(
        self,
        fn: Callable[..., Any],
        *,
        label: str = "Running simulation...",
        task_group: str | None = None,
        cancel_previous_in_group: bool = False,
        pass_partial: bool = False,
        on_partial: Callable[[Any], None] | None = None,
        on_finished: Callable[[Any], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_cancelled: Callable[[], None] | None = None,
    ) -> str:
        """Submit a task to the thread pool, returning its unique `task_id`."""
        if cancel_previous_in_group and task_group is not None:
            for tid, task in list(self._tasks.items()):
                if tid.startswith(f"{task_group}:"):
                    task.cancel()

        self._counter += 1
        prefix = task_group or "task"
        task_id = f"{prefix}:{self._counter}"

        task = SimulationTask(
            task_id, fn, on_done=self._cleanup_task, pass_partial=pass_partial
        )
        task.signals.progress.connect(
            lambda c, t, msg, tid=task_id: self.task_progress.emit(tid, c, t, msg)
        )
        task.signals.partial.connect(
            lambda payload, tid=task_id: self._handle_partial(tid, payload, on_partial)
        )
        task.signals.finished.connect(
            lambda res, tid=task_id: self._handle_finished(tid, res, on_finished)
        )
        task.signals.error.connect(
            lambda err, tid=task_id: self._handle_error(tid, err, on_error)
        )
        task.signals.cancelled.connect(
            lambda tid=task_id: self._handle_cancelled(tid, on_cancelled)
        )

        self._tasks[task_id] = task
        self.busy_changed.emit(True)
        self.task_started.emit(task_id, label)
        self._pool.start(task)
        return task_id

    def _handle_partial(
        self, task_id: str, payload: Any, cb: Callable[[Any], None] | None
    ) -> None:
        if cb is not None:
            cb(payload)
        self.task_partial.emit(task_id, payload)

    def _handle_finished(
        self, task_id: str, res: Any, cb: Callable[[Any], None] | None
    ) -> None:
        if cb is not None:
            cb(res)
        self.task_finished.emit(task_id, res)

    def _handle_error(
        self, task_id: str, err: str, cb: Callable[[str], None] | None
    ) -> None:
        if cb is not None:
            cb(err)
        self.task_error.emit(task_id, err)

    def _handle_cancelled(
        self, task_id: str, cb: Callable[[], None] | None
    ) -> None:
        if cb is not None:
            cb()
        self.task_cancelled.emit(task_id)

    def _cleanup_task(self, task_id: str) -> None:
        task = self._tasks.pop(task_id, None)
        if task is not None:
            self._retired.append(task)
            if len(self._retired) > 32:
                self._retired = self._retired[-16:]
        self.busy_changed.emit(len(self._tasks) > 0)

    def cancel_all(self) -> None:
        for task in list(self._tasks.values()):
            task.cancel()

    def wait_for_done(self, msecs: int = 10000) -> bool:
        return self._pool.waitForDone(msecs)
