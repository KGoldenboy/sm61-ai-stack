#!/usr/bin/env python3
"""Probe Linux page-cache residency with mmap + mincore without reading file bytes."""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import re
import sys
import time

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
CHUNK_SIZE = 64 * 1024 * 1024
PLE_WARN_BYTES = 2048 * 1024 * 1024
PLE_BASENAME_RE = re.compile(r"(^|[-_.])ple([-_.]|$)")

_LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
_LIBC.mmap.restype = ctypes.c_void_p
_LIBC.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_LIBC.mincore.restype = ctypes.c_int
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
_LIBC.munmap.restype = ctypes.c_int
_LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

PROT_READ = 1
MAP_SHARED = 1
MAP_FAILED = ctypes.c_void_p(-1).value


def probe_file(path: str, chunk_size: int | None = None) -> tuple[int, int]:
    """Return (resident_bytes, total_bytes) using mincore on read-only mmap chunks."""
    chunk = CHUNK_SIZE if chunk_size is None else chunk_size
    if chunk <= 0:
        raise ValueError("chunk_size must be positive")
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return 0, 0
        resident = 0
        offset = 0
        # shortcut: mincore only, exotic filesystems returning ENOMEM raise OSError
        while offset < size:
            length = min(chunk, size - offset)
            addr = _LIBC.mmap(None, length, PROT_READ, MAP_SHARED, fd, offset)
            if addr == MAP_FAILED:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), path)
            try:
                npages = (length + PAGE_SIZE - 1) // PAGE_SIZE
                vec = (ctypes.c_ubyte * npages)()
                if _LIBC.mincore(addr, length, vec) != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err), path)
                resident_pages = sum(b & 1 for b in vec)
                resident += min(resident_pages * PAGE_SIZE, length)
            finally:
                _LIBC.munmap(addr, length)
            offset += length
        return resident, size
    finally:
        os.close(fd)


def read_meminfo() -> tuple[float, float]:
    """Return (MemAvailable MiB, Cached MiB) from /proc/meminfo."""
    values: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="ascii") as fp:
        for line in fp:
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("MemAvailable:", "Cached:"):
                values[parts[0][:-1]] = int(parts[1])
    return (
        round(values.get("MemAvailable", 0) / 1024.0, 2),
        round(values.get("Cached", 0) / 1024.0, 2),
    )


def is_ple_path(path: str) -> bool:
    return bool(PLE_BASENAME_RE.search(os.path.basename(path).lower()))


def warning_reason_for(path: str, resident_bytes: int) -> str | None:
    if is_ple_path(path) and resident_bytes > PLE_WARN_BYTES:
        return "PAGE_CACHE_PRESSURE_WARN"
    return None


def build_report(path: str) -> dict:
    resident_bytes, total_bytes = probe_file(path)
    mem_available_mib, mem_cached_mib = read_meminfo()
    reason = warning_reason_for(path, resident_bytes)
    return {
        "file": path,
        "resident_mib": round(resident_bytes / 1048576.0, 2),
        "total_mib": round(total_bytes / 1048576.0, 2),
        "resident_pct": round(100.0 * resident_bytes / total_bytes, 2) if total_bytes else 0.0,
        "mem_available_mib": mem_available_mib,
        "mem_cached_mib": mem_cached_mib,
        "warn": reason is not None,
        "warning_reason": reason,
    }


def print_human(report: dict) -> None:
    print(f"file: {report['file']}")
    print(f"resident_mib: {report['resident_mib']}")
    print(f"total_mib: {report['total_mib']}")
    print(f"resident_pct: {report['resident_pct']}")
    print(f"mem_available_mib: {report['mem_available_mib']}")
    print(f"mem_cached_mib: {report['mem_cached_mib']}")
    print(f"warn: {str(report['warn']).lower()}")
    print(f"warning_reason: {report['warning_reason']}")
    if report["warn"]:
        print(f"WARNING: {report['warning_reason']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="file to probe")
    parser.add_argument("--watch-sec", type=int, default=0, help="sample interval in seconds (0 = once)")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)
    if args.watch_sec < 0:
        parser.error("--watch-sec must be >= 0")
    if not os.path.exists(args.file):
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 1
    if not os.path.isfile(args.file):
        print(f"error: not a regular file: {args.file}", file=sys.stderr)
        return 1

    def emit() -> None:
        report = build_report(args.file)
        if args.json:
            print(json.dumps(report, ensure_ascii=False), flush=True)
        else:
            print_human(report)
            sys.stdout.flush()

    try:
        if args.watch_sec == 0:
            emit()
            return 0
        while True:
            emit()
            time.sleep(args.watch_sec)
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        return 0
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
