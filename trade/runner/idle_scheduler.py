"""Run deferred work serially after the live event queue drains."""

from collections.abc import Callable
from dataclasses import dataclass
import threading
import time


@dataclass
class IdleTask:
    name: str
    run: Callable[[], None]
    interval: float
    next_due: float = 0


class IdleScheduler:
    """One coalescing wake signal, with no independent scheduling timer."""

    def __init__(self, logger, wait_for_execution, is_idle):
        self.logger = logger
        self._wait_for_execution = wait_for_execution
        self._is_idle = is_idle
        self._tasks = []
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, name="idle-scheduler", daemon=True)

    def add(self, name, run, *, interval=0):
        self._tasks.append(IdleTask(name, run, interval))

    def start(self):
        if self._tasks:
            self._worker.start()

    def notify(self):
        self._wake.set()

    def is_idle(self):
        return not self._stop.is_set() and not self._wake.is_set() and self._is_idle()

    def close(self):
        self._stop.set()
        self._wake.set()
        if self._worker.ident is not None:
            self._worker.join()

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._stop.is_set():
                return
            self._wait_for_execution()
            for task in self._tasks:
                if not self.is_idle():
                    break
                if time.monotonic() < task.next_due:
                    continue
                try:
                    task.run()
                except Exception as exc:
                    # Network exceptions may contain signed request URLs.
                    self.logger.error("Idle task failed | task=%s error=%s", task.name, type(exc).__name__)
                else:
                    task.next_due = time.monotonic() + task.interval
