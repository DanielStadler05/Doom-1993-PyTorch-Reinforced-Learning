"""OS-level performance helpers (Windows focused; best-effort no-ops elsewhere).

Why this module exists
----------------------
ViZDoom runs the game engine in a separate process (``vizdoom.exe``) and
synchronises every action through an IPC message queue.  On Windows 11 an
idle background engine process is subject to EcoQoS / power throttling and a
coarse (15.6 ms) timer resolution.  A single engine round-trip then costs
tens of milliseconds whenever there is even a ~1 ms gap between two
``make_action`` calls (for example while a neural network chooses the next
action), which makes RL training painfully slow.

The helpers below, all safe and best-effort:

* request a 1 ms timer resolution for the calling process,
* disable Windows power throttling for the controller and engine processes,
* optionally pin controller/worker processes and engine processes to
  separate logical CPUs so they do not preempt each other.

On Linux/macOS every function is a harmless no-op.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Sequence

_IS_WINDOWS = sys.platform == "win32"
_TIMER_ACTIVE = False

_PROCESS_SET_INFORMATION = 0x0200
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_POWER_THROTTLING = 4
_POWER_THROTTLING_CURRENT_VERSION = 1
_POWER_THROTTLING_EXECUTION_SPEED = 0x1
_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4

if _IS_WINDOWS:  # pragma: no cover - Windows only
    import ctypes
    from ctypes import wintypes

    class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _kernel32.SetProcessInformation.restype = wintypes.BOOL


def request_high_resolution_timer(ms: int = 1) -> bool:
    """Ask Windows for a 1 ms timer resolution for the current process."""
    global _TIMER_ACTIVE
    if not _IS_WINDOWS:
        return False
    try:
        if not _TIMER_ACTIVE:
            winmm = ctypes.WinDLL("winmm")
            winmm.timeBeginPeriod(int(ms))
            _TIMER_ACTIVE = True
        return True
    except Exception:
        return False


def disable_power_throttling(pid: int | None = None) -> bool:
    """Turn off Windows EcoQoS power throttling for ``pid`` (default: self)."""
    if not _IS_WINDOWS:
        return False
    try:
        if pid is None:
            pid = os.getpid()
        handle = _kernel32.OpenProcess(
            _PROCESS_SET_INFORMATION | _PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            return False
        try:
            state = _PROCESS_POWER_THROTTLING_STATE(
                _POWER_THROTTLING_CURRENT_VERSION,
                _POWER_THROTTLING_EXECUTION_SPEED | _POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
                0,  # both throttles disabled
            )
            ok = _kernel32.SetProcessInformation(
                handle,
                _PROCESS_POWER_THROTTLING,
                ctypes.byref(state),
                ctypes.sizeof(state),
            )
            return bool(ok)
        finally:
            _kernel32.CloseHandle(handle)
    except Exception:
        return False


def pin_process(pid: int, cpus: Sequence[int]) -> bool:
    """Restrict a process to the given logical CPUs (best effort)."""
    try:
        import psutil

        proc = psutil.Process(int(pid))
        proc.cpu_affinity([int(c) for c in cpus])
        return True
    except Exception:
        return False


def pin_current_process(core: int | None) -> bool:
    if core is None:
        return False
    return pin_process(os.getpid(), [int(core)])


def available_cpus() -> list[int]:
    """Logical CPUs this process may run on."""
    try:
        import psutil

        cpus = sorted(int(c) for c in psutil.Process().cpu_affinity())
        if cpus:
            return cpus
    except Exception:
        pass
    count = os.cpu_count() or 1
    return list(range(count))


def find_engine_pids() -> list[int]:
    """PIDs of ``vizdoom.exe`` child processes spawned by this process."""
    try:
        import psutil

        me = psutil.Process()
        return [
            int(child.pid)
            for child in me.children(recursive=True)
            if "vizdoom" in child.name().lower()
        ]
    except Exception:
        return []


def tune_engine_processes(engine_core: int | None = None) -> list[int]:
    """Disable power throttling (and optionally pin) this process's ViZDoom engines."""
    pids = find_engine_pids()
    if not _IS_WINDOWS:
        return pids
    for pid in pids:
        disable_power_throttling(pid)
        if engine_core is not None:
            pin_process(pid, [int(engine_core)])
    return pids


def optimize_current_process() -> None:
    """High-resolution timer + no power throttling for the calling process."""
    request_high_resolution_timer(1)
    disable_power_throttling(os.getpid())


def plan_core_assignments(
    n_envs: int, subprocess: bool, cpus: Sequence[int] | None = None
) -> dict[str, Any]:
    """Build a simple, non-overlapping CPU plan for controller, workers and engines.

    Returns ``{"controller": int | None, "workers": [...], "engines": [...]}``.
    On machines with fewer than three logical CPUs (or on non-Windows systems,
    where the workaround is unnecessary) all entries are ``None``.
    """
    n_envs = max(1, int(n_envs))
    empty = {"controller": None, "workers": [None] * n_envs, "engines": [None] * n_envs}
    if not _IS_WINDOWS:
        return empty
    cpu_list = sorted(int(c) for c in (cpus if cpus is not None else available_cpus()))
    if len(cpu_list) < 3:
        return empty
    # Optional rotation so several training runs can share one machine with
    # disjoint core sets (set DOOM_RL_CPU_OFFSET or pass --cpu-offset).
    try:
        offset = int(os.environ.get("DOOM_RL_CPU_OFFSET", "0") or 0) % len(cpu_list)
    except ValueError:
        offset = 0
    if offset:
        cpu_list = cpu_list[offset:] + cpu_list[:offset]

    if not subprocess:
        # All envs live in the controller process.  The controller runs on the
        # third CPU and engine i on CPU 1+i (CPU 0 is left for the OS because
        # engines run noticeably slower there).
        controller = cpu_list[2]
        reserved = {controller, cpu_list[1], 0}
        engine_order = [cpu_list[1]] + [c for c in cpu_list if c not in reserved] + [0]
        engines = [engine_order[i % len(engine_order)] for i in range(n_envs)]
        return {"controller": controller, "workers": [None] * n_envs, "engines": engines}

    # Subprocess workers: CPU 0 runs the controller (PPO updates + policy
    # inference), the remaining CPUs are grouped into (worker, engine) pairs.
    controller = cpu_list[0]
    rest = cpu_list[1:]
    pairs = len(rest) // 2
    if pairs < 1:
        return empty
    workers = [rest[2 * (i % pairs)] for i in range(n_envs)]
    engines = [rest[2 * (i % pairs) + 1] for i in range(n_envs)]
    return {"controller": controller, "workers": workers, "engines": engines}
