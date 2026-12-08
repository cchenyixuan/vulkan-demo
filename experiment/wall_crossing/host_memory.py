"""
host_memory.py - the host's memory as Windows reports it (ctypes, no extra package), for the 5.5.4 follow-up
(2026-12-08): the 32M crossing runs failed to load with MemoryError; the brief asks for the available memory before
the runs and the host-memory peak of every crossing run.

  system_memory()          physical memory (total, available) and the commit charge (limit = RAM + page file,
                           available): numpy raises MemoryError when a commit would pass the limit
  process_memory(handle)   one process's working set and private commit, with Windows' own peaks of both
  disk_free(path)          free bytes of a drive
  Sampler(pid, path)       a thread that writes (time, the process's working set / private commit, the system's
                           available memory / commit) every `period` seconds to a CSV and keeps the extremes

Windows keeps a process's peak counters after it exits as long as a handle to it is open (subprocess.Popen keeps
one), so process_memory(popen._handle) after the exit gives the exact peaks.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import shutil
import threading
import time

GIB = float(1 << 30)


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
TH32CS_SNAPPROCESS = 0x2
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
_kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
_kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
                                              wintypes.DWORD]


def system_memory() -> dict:
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx")
    return {"physical_total_gib": status.ullTotalPhys / GIB, "physical_available_gib": status.ullAvailPhys / GIB,
            "commit_limit_gib": status.ullTotalPageFile / GIB, "commit_available_gib": status.ullAvailPageFile / GIB}


def process_memory(handle) -> dict | None:
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    if not _kernel32.K32GetProcessMemoryInfo(wintypes.HANDLE(int(handle)), ctypes.byref(counters), counters.cb):
        return None
    return {"working_set_gib": counters.WorkingSetSize / GIB, "working_set_peak_gib": counters.PeakWorkingSetSize / GIB,
            "private_gib": counters.PrivateUsage / GIB, "private_peak_gib": counters.PeakPagefileUsage / GIB}


def disk_free(path: str = "C:\\") -> float:
    return shutil.disk_usage(path).free / GIB


def child_processes(pid: int) -> list:
    """(pid, executable) of the processes whose parent is pid."""
    snapshot = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snapshot or snapshot == wintypes.HANDLE(-1).value:
        return []
    out = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        more = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            if entry.th32ParentProcessID == pid:
                out.append((int(entry.th32ProcessID), entry.szExeFile))
            more = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(snapshot)
    return out


class Sampler(threading.Thread):
    """Samples a process (by pid) and the system every `period` s until stop(); rows go to `path` (CSV). A venv's
    python.exe is a launcher that starts the real interpreter as its child: the sampler follows that child (the
    process measured is the launcher's python child when there is one) and keeps a handle to it, so that stop() can
    read Windows' peak counters after the exit."""

    def __init__(self, pid: int, path, period: float = 0.5):
        super().__init__(daemon=True)
        self.pid, self.path, self.period = pid, path, period
        self.halt = threading.Event()
        self.began = time.time()
        self.handle = None
        self.measured_pid = None
        self.extremes = {"physical_available_min_gib": None, "commit_available_min_gib": None,
                         "private_max_gib": None, "private_max_at_seconds": None, "samples": 0}

    def follow(self) -> None:
        children = [pid for pid, executable in child_processes(self.pid) if executable.lower() == "python.exe"]
        target = children[0] if children else None
        if target is not None and target != self.measured_pid:
            handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, target)
            if handle:
                if self.handle:
                    _kernel32.CloseHandle(self.handle)
                self.handle, self.measured_pid = handle, target

    def run(self) -> None:
        with open(self.path, "w", encoding="utf-8", newline="\n") as out:
            out.write("seconds,process_working_set_gib,process_private_gib,system_physical_available_gib,"
                      "system_commit_available_gib\n")
            while not self.halt.is_set():
                if self.handle is None:
                    self.follow()
                system = system_memory()
                process = process_memory(self.handle) if self.handle else None
                seconds = time.time() - self.began
                out.write(f"{seconds:.2f},"
                          + (f"{process['working_set_gib']:.4f},{process['private_gib']:.4f}," if process else ",,")
                          + f"{system['physical_available_gib']:.4f},{system['commit_available_gib']:.4f}\n")
                e = self.extremes
                e["samples"] += 1
                for key, value in (("physical_available_min_gib", system["physical_available_gib"]),
                                   ("commit_available_min_gib", system["commit_available_gib"])):
                    e[key] = value if e[key] is None else min(e[key], value)
                if process and (e["private_max_gib"] is None or process["private_gib"] > e["private_max_gib"]):
                    e["private_max_gib"], e["private_max_at_seconds"] = process["private_gib"], seconds
                self.halt.wait(self.period)

    def stop(self) -> dict:
        """Ends the sampling; the extremes plus Windows' own peaks of the measured process (read after its exit)."""
        self.halt.set()
        self.join(timeout=10)
        out = dict(self.extremes)
        out["measured_pid"] = self.measured_pid
        if self.handle:
            final = process_memory(self.handle)
            _kernel32.CloseHandle(self.handle)
            self.handle = None
            if final:
                out["private_peak_gib"] = final["private_peak_gib"]
                out["working_set_peak_gib"] = final["working_set_peak_gib"]
        return out
