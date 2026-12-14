"""Time-bounded local child processes with group-scoped cancellation."""
from contextlib import contextmanager
import os
import signal
import subprocess
import threading
import time


class CleanupError(RuntimeError):
    """Termination failed after a timeout or interruption."""

    def __init__(self, cause, error):
        super().__init__(f"{cause}: process cleanup failed: {error}")
        self.interrupted = isinstance(cause, KeyboardInterrupt)


@contextmanager
def _cancellation_handlers(handler):
    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGBREAK"):
        signals.append(signal.SIGBREAK)
    previous = {}

    if threading.current_thread() is threading.main_thread():
        previous = {sig: signal.signal(sig, handler) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def termination_as_interrupt():
    """Allow a parent supervisor to cancel a runner and its active child."""
    # An asynchronous shell child may inherit SIGINT ignored.
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    return _cancellation_handlers(interrupt)


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return False
    return True


def _terminate(child, grace, cooperative):
    if os.name == "posix":
        if _signal_group(child.pid, signal.SIGTERM):
            deadline = time.monotonic()+grace
            while time.monotonic() < deadline:
                child.poll()
                if not _signal_group(child.pid, 0):
                    break
                time.sleep(.03)
            else:
                _signal_group(child.pid, signal.SIGKILL)
    elif child.poll() is None:
        if cooperative:
            try:
                child.send_signal(signal.CTRL_BREAK_EVENT)
                child.wait(timeout=grace)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if child.poll() is None:
            killed = subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)],
                                    capture_output=True, timeout=10, check=False)
            if killed.returncode and child.poll() is None:
                raise OSError(killed.stderr.decode(errors="replace"))
    child.wait(timeout=5)


def run_tree(cmd, *, cwd, env, stdout, stderr, timeout, check=False, cooperative=False):
    """Stream logs and reap the runner; timeout and interruption keep their types."""
    group = {"start_new_session": True} if os.name == "posix" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    with termination_as_interrupt():
        child = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                 shell=False, **group)
        try:
            code = child.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            try:
                # A cooperating L5 runner needs enough time to stop its independent stage.
                with _cancellation_handlers(signal.SIG_IGN):
                    _terminate(child, 8 if cooperative else 1, cooperative)
            except (OSError, subprocess.SubprocessError) as error:
                raise CleanupError(exc, error) from error
            raise
    if check and code:
        raise subprocess.CalledProcessError(code, cmd)
    return subprocess.CompletedProcess(cmd, code)
