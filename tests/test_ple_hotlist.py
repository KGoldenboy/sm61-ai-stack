#!/usr/bin/env python3
"""Tests for PLE page-cache audit and expert hotlist tool (CPU-only, temp files)."""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "scripts" / "ple-pagecache-audit.py"
HOTLIST_SCRIPT = ROOT / "scripts" / "expert-hotlist-tool.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def run_cmd(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


AUDIT = load_module("ple_pagecache_audit", AUDIT_SCRIPT)


def build_strp(
    pairs: list[tuple[int, int]],
    n_layers: int,
    n_expert: int,
    slots: int,
    *,
    version: int = 1,
    include_table: bool = True,
    table: list[int] | None = None,
    trailing: bytes | None = None,
) -> bytes:
    header = struct.pack("<4s5I", b"STRP", version, n_layers, n_expert, slots, len(pairs))
    pair_bytes = b"".join(struct.pack("<HH", layer, expert) for layer, expert in pairs)
    if trailing is not None:
        return header + pair_bytes + trailing
    if include_table:
        if table is None:
            table = [-1] * (n_layers * n_expert)
            for rank, (layer, expert) in enumerate(pairs):
                table[layer * n_expert + expert] = rank
        return header + pair_bytes + struct.pack(f"<{len(table)}i", *table)
    return header + pair_bytes


def build_extensa(
    scores_by_gid: dict[int, float],
    *,
    total_samples: int = 1000,
    n_exp: int = 10240,
    magic: bytes = b"EXWP0001",
) -> bytes:
    scores = [0.0] * 10240
    for gid, score in scores_by_gid.items():
        scores[gid] = score
    return magic + struct.pack("<IQ", n_exp, total_samples) + struct.pack("<10240f", *scores)


class PlePagecacheAuditTests(unittest.TestCase):
    def test_json_small_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.gguf"
            path.write_bytes(b"x" * (256 * 1024))
            res = run_cmd(AUDIT_SCRIPT, "--file", str(path), "--json", "--watch-sec", "0")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(
                set(data),
                {
                    "file",
                    "resident_mib",
                    "total_mib",
                    "resident_pct",
                    "mem_available_mib",
                    "mem_cached_mib",
                    "warn",
                    "warning_reason",
                },
            )
            self.assertEqual(data["file"], str(path))
            self.assertEqual(data["total_mib"], 0.25)
            self.assertGreaterEqual(data["resident_mib"], 0.0)
            self.assertLessEqual(data["resident_mib"], data["total_mib"])
            self.assertGreaterEqual(data["resident_pct"], 0.0)
            self.assertLessEqual(data["resident_pct"], 100.0)
            self.assertGreaterEqual(data["mem_available_mib"], 0.0)
            self.assertGreaterEqual(data["mem_cached_mib"], 0.0)
            self.assertIs(data["warn"], False)
            self.assertIsNone(data["warning_reason"])

    def test_human_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ple-model.gguf"
            path.write_bytes(b"abc")
            res = run_cmd(AUDIT_SCRIPT, "--file", str(path))
            self.assertEqual(res.returncode, 0, res.stderr)
            for key in (
                "file:",
                "resident_mib:",
                "total_mib:",
                "resident_pct:",
                "mem_available_mib:",
                "mem_cached_mib:",
                "warn: false",
                "warning_reason: None",
            ):
                self.assertIn(key, res.stdout)

    def test_zero_size_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.bin"
            path.write_bytes(b"")
            res = run_cmd(AUDIT_SCRIPT, "--file", str(path), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["resident_mib"], 0.0)
            self.assertEqual(data["total_mib"], 0.0)
            self.assertEqual(data["resident_pct"], 0.0)

    def test_missing_file_and_negative_watch(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.gguf"
            res = run_cmd(AUDIT_SCRIPT, "--file", str(missing), "--json")
            self.assertNotEqual(res.returncode, 0)
            path = Path(tmp) / "f.bin"
            path.write_bytes(b"data")
            res = run_cmd(AUDIT_SCRIPT, "--file", str(path), "--watch-sec", "-1")
            self.assertNotEqual(res.returncode, 0)

    def test_warning_logic_and_report(self):
        self.assertEqual(
            AUDIT.warning_reason_for("qwen4-engram-ple-iq4.gguf", 2049 * 1048576),
            "PAGE_CACHE_PRESSURE_WARN",
        )
        self.assertIsNone(AUDIT.warning_reason_for("qwen4-engram-ple-iq4.gguf", 2048 * 1048576))
        self.assertEqual(
            AUDIT.warning_reason_for("/x/some_PLE_file.gguf", 4096 * 1048576),
            "PAGE_CACHE_PRESSURE_WARN",
        )
        self.assertIsNone(AUDIT.warning_reason_for("model.gguf", 8192 * 1048576))
        for name in ("sample.gguf", "example.gguf", "simple.gguf", "triple.gguf"):
            self.assertIsNone(AUDIT.warning_reason_for(name, 8192 * 1048576), msg=name)
        self.assertEqual(
            AUDIT.warning_reason_for("ple-model.gguf", 4096 * 1048576),
            "PAGE_CACHE_PRESSURE_WARN",
        )
        with mock.patch.object(
            AUDIT, "probe_file", return_value=(2049 * 1048576, 4096 * 1048576)
        ), mock.patch.object(AUDIT, "read_meminfo", return_value=(100.0, 200.0)):
            report = AUDIT.build_report("/models/qwen4-engram-ple-iq4.gguf")
        self.assertTrue(report["warn"])
        self.assertEqual(report["warning_reason"], "PAGE_CACHE_PRESSURE_WARN")
        self.assertEqual(report["resident_mib"], 2049.0)
        self.assertEqual(report["total_mib"], 4096.0)
        self.assertEqual(report["resident_pct"], 50.02)

    def test_chunked_probe_and_sparse_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunked.bin"
            path.write_bytes(b"z" * (64 * 1024))
            original = AUDIT.CHUNK_SIZE
            AUDIT.CHUNK_SIZE = AUDIT.PAGE_SIZE * 4
            try:
                resident, total = AUDIT.probe_file(str(path))
            finally:
                AUDIT.CHUNK_SIZE = original
            self.assertEqual(total, 64 * 1024)
            self.assertGreaterEqual(resident, 0)
            self.assertLessEqual(resident, total)

            sparse = Path(tmp) / "sparse.bin"
            with open(sparse, "wb") as fp:
                fp.truncate(16 * 1024 * 1024)
            resident, total = AUDIT.probe_file(str(sparse))
            self.assertEqual(total, 16 * 1024 * 1024)
            self.assertGreaterEqual(resident, 0)
            self.assertLessEqual(resident, total)


class HotlistFormatTests(unittest.TestCase):
    def assert_hotlist_schema(self, payload: dict, fmt: str, profile: str, slots: int):
        self.assertEqual(set(payload), {"format", "profile", "vram_slots", "layers"})
        self.assertEqual(payload["format"], fmt)
        self.assertEqual(payload["profile"], profile)
        self.assertEqual(payload["vram_slots"], slots)
        self.assertIsInstance(payload["layers"], dict)
        for layer, experts in payload["layers"].items():
            self.assertIsInstance(layer, str)
            self.assertTrue(layer.isdigit())
            self.assertIsInstance(experts, list)
            for expert in experts:
                self.assertIsInstance(expert, int)

    def test_strata_valid_with_table_and_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.strp"
            pairs = [(1, 0), (0, 2), (1, 1), (0, 0)]
            path.write_bytes(build_strp(pairs, 2, 3, 6))
            out = Path(tmp) / "nested" / "hotlist.json"
            res = run_cmd(
                HOTLIST_SCRIPT,
                "--profile", str(path),
                "--format", "auto",
                "--vram-slots", "2",
                "--out-hotlist", str(out),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("format: strata", res.stdout)
            self.assertIn("rank-only", res.stdout)
            self.assertIn("2/4", res.stdout)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["nested", "profile.strp"])
            self.assertEqual([p.name for p in out.parent.iterdir()], ["hotlist.json"])
            payload = json.loads(out.read_text())
            self.assert_hotlist_schema(payload, "strata", str(path), 2)
            self.assertEqual(payload["layers"], {"0": [2], "1": [0]})

    def test_strata_no_table_and_numeric_layer_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.strp"
            pairs = [(10, 1), (2, 5)]
            path.write_bytes(build_strp(pairs, 11, 6, 66, include_table=False))
            before = sorted(p.name for p in Path(tmp).iterdir())
            out = Path(tmp) / "h.json"
            res = run_cmd(
                HOTLIST_SCRIPT,
                "--profile", str(path),
                "--vram-slots", "10",
                "--out-hotlist", str(out),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("table=absent", res.stdout)
            self.assertIn("1.000000", res.stdout)
            payload = json.loads(out.read_text())
            self.assertEqual(list(payload["layers"].keys()), ["2", "10"])
            self.assertEqual(payload["layers"], {"2": [5], "10": [1]})
            # no --out-hotlist must not write files
            after = sorted(p.name for p in Path(tmp).iterdir())
            self.assertEqual(after, sorted(before + ["h.json"]))
            out.unlink()
            res = run_cmd(HOTLIST_SCRIPT, "--profile", str(path), "--vram-slots", "10")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), before)

    def test_strata_invalid(self):
        valid_pairs = [(0, 0), (0, 1)]
        valid = build_strp(valid_pairs, 2, 2, 4)
        bad_table = [-1, -1, -1, -1]
        cases = {
            "short": b"STRP\x01\x00\x00\x00",
            "version": build_strp(valid_pairs, 2, 2, 4, version=2),
            "zero_layers": build_strp([], 0, 2, 0, include_table=False),
            "ranked_too_big": build_strp(valid_pairs, 2, 2, 1, include_table=False),
            "truncated": struct.pack("<4s5I", b"STRP", 1, 2, 2, 4, 4) + struct.pack("<HH", 0, 0),
            "oob": build_strp([(2, 0)], 2, 2, 4, include_table=False),
            "duplicate": build_strp([(0, 1), (0, 1)], 2, 2, 4, include_table=False),
            "trailing_short": build_strp(valid_pairs, 2, 2, 4, trailing=b"\x00\x00"),
            "table_mismatch": build_strp(
                valid_pairs, 2, 2, 4, include_table=False, trailing=struct.pack("<4i", *bad_table)
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in cases.items():
                with self.subTest(name=name):
                    path = Path(tmp) / f"{name}.strp"
                    path.write_bytes(data)
                    res = run_cmd(HOTLIST_SCRIPT, "--profile", str(path), "--vram-slots", "2")
                    self.assertNotEqual(res.returncode, 0, f"{name}: {res.stdout}")
                    self.assertIn("error:", res.stderr)

            bad_magic = Path(tmp) / "badmagic.strp"
            bad_magic.write_bytes(b"XXXX" + valid[4:])
            res = run_cmd(HOTLIST_SCRIPT, "--profile", str(bad_magic), "--vram-slots", "2")
            self.assertNotEqual(res.returncode, 0)
            res = run_cmd(
                HOTLIST_SCRIPT, "--profile", str(bad_magic), "--format", "strata", "--vram-slots", "2"
            )
            self.assertNotEqual(res.returncode, 0)

    def test_polystrata_sorting_coverage_layer40(self):
        text = (
            "10 1 10\n"
            "2 5 10\n"
            "0 1 10\n"
            "40 3 25\n"
            "1 0 30\n"
            "1 5 5\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poly-expert-profile.bin"
            path.write_text(text)
            out = Path(tmp) / "hotlist.json"
            res = run_cmd(
                HOTLIST_SCRIPT,
                "--profile", str(path),
                "--vram-slots", "5",
                "--out-hotlist", str(out),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("format: polystrata", res.stdout)
            self.assertIn("layer 40", res.stderr)
            self.assertIn("0.944444", res.stdout)  # 85/90
            payload = json.loads(out.read_text())
            self.assert_hotlist_schema(payload, "polystrata", str(path), 5)
            self.assertEqual(
                payload["layers"],
                {"0": [1], "1": [0], "2": [5], "10": [1], "40": [3]},
            )
            self.assertEqual(list(payload["layers"].keys()), ["0", "1", "2", "10", "40"])

    def test_polystrata_crlf_trailing_whitespace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poly.txt"
            path.write_bytes(b"1 2 3  \r\n0 1 4\t\r\n")
            out = Path(tmp) / "h.json"
            res = run_cmd(
                HOTLIST_SCRIPT,
                "--profile", str(path),
                "--format", "polystrata",
                "--vram-slots", "1",
                "--out-hotlist", str(out),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["layers"], {"0": [1]})

    def test_polystrata_invalid(self):
        big = 1 << 62
        cases = {
            "nonascii": b"0 1 3\n\xc3\xa9 1 2\n",
            "wrong_tokens": b"0 1\n",
            "extra_tokens": b"0 1 2 3\n",
            "non_int": b"0 x 3\n",
            "float": b"0 1 2.5\n",
            "underscore": b"0 1 1_0\n",
            "neg_layer": b"-1 0 3\n",
            "neg_expert": b"0 -1 3\n",
            "zero_count": b"0 1 0\n",
            "neg_count": b"0 1 -5\n",
            "count_big": f"0 1 {big}\n".encode(),
            "duplicate": b"0 1 3\n0 1 4\n",
            "layer41": b"41 0 1\n",
            "expert256": b"0 256 1\n",
            "empty": b"",
            "blank_line": b"0 1 2\n\n0 2 3\n",
            "comment": b"0 1 2\n#x\n",
            "bare_cr": b"0 1 2\r0 2 3\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in cases.items():
                with self.subTest(name=name):
                    path = Path(tmp) / f"{name}.txt"
                    path.write_bytes(data)
                    res = run_cmd(HOTLIST_SCRIPT, "--profile", str(path), "--vram-slots", "4")
                    self.assertNotEqual(res.returncode, 0, f"{name}: {res.stdout}")
                    self.assertIn("error:", res.stderr)

    def test_extensa_valid_selection_and_sanity_warning(self):
        # gids: (19,138)=5002, (0,5)=5, (19,0)=4864
        data = build_extensa({5002: 100.0, 5: 50.0, 4864: 50.0}, total_samples=1000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warm-cache.bin"
            path.write_bytes(data)
            out = Path(tmp) / "h.json"
            res = run_cmd(
                HOTLIST_SCRIPT,
                "--profile", str(path),
                "--vram-slots", "2",
                "--out-hotlist", str(out),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("format: extensa", res.stdout)
            self.assertIn("0.750000", res.stdout)
            self.assertIn("max_score=100.0", res.stdout)
            self.assertIn("total_samples=1000", res.stdout)
            self.assertNotIn("warning", res.stderr)
            payload = json.loads(out.read_text())
            self.assert_hotlist_schema(payload, "extensa", str(path), 2)
            self.assertEqual(payload["layers"], {"0": [5], "19": [138]})

            res_all = run_cmd(
                HOTLIST_SCRIPT, "--profile", str(path), "--vram-slots", "10", "--out-hotlist", str(out)
            )
            self.assertEqual(res_all.returncode, 0, res_all.stderr)
            payload_all = json.loads(out.read_text())
            self.assertEqual(payload_all["layers"], {"0": [5], "19": [138, 0]})
            self.assertIn("1.000000", res_all.stdout)

            warn_path = Path(tmp) / "warn.bin"
            warn_path.write_bytes(build_extensa({5002: 100.0}, total_samples=50))
            res_warn = run_cmd(HOTLIST_SCRIPT, "--profile", str(warn_path), "--vram-slots", "1")
            self.assertEqual(res_warn.returncode, 0, res_warn.stderr)
            self.assertIn("warning", res_warn.stderr)
            self.assertIn("total_samples", res_warn.stderr)

    def test_extensa_invalid(self):
        good = build_extensa({5002: 100.0})
        cases = {
            "short": good[:-1],
            "long": good + b"\x00",
            "n_exp": build_extensa({5002: 100.0}, n_exp=10239),
            "nan": build_extensa({5002: float("nan")}),
            "inf": build_extensa({5002: float("inf")}),
            "negative": build_extensa({5002: -1.0}),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in cases.items():
                with self.subTest(name=name):
                    path = Path(tmp) / f"{name}.bin"
                    path.write_bytes(data)
                    res = run_cmd(HOTLIST_SCRIPT, "--profile", str(path), "--vram-slots", "2")
                    self.assertNotEqual(res.returncode, 0, f"{name}: {res.stdout}")
                    self.assertIn("error:", res.stderr)
            bad_magic = Path(tmp) / "badmagic.bin"
            bad_magic.write_bytes(build_extensa({5002: 100.0}, magic=b"EXWP0002"))
            res = run_cmd(
                HOTLIST_SCRIPT, "--profile", str(bad_magic), "--format", "extensa", "--vram-slots", "2"
            )
            self.assertNotEqual(res.returncode, 0)

    def test_format_mismatch_and_cli_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            text_path = Path(tmp) / "poly.txt"
            text_path.write_text("0 1 5\n")
            strp_path = Path(tmp) / "p.strp"
            strp_path.write_bytes(build_strp([(0, 0)], 1, 1, 1))
            ext_path = Path(tmp) / "e.bin"
            ext_path.write_bytes(build_extensa({0: 5.0}))

            res = run_cmd(
                HOTLIST_SCRIPT, "--profile", str(text_path), "--format", "polystrata", "--vram-slots", "1"
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            for path, fmt in (
                (text_path, "strata"),
                (text_path, "extensa"),
                (strp_path, "polystrata"),
                (ext_path, "strata"),
            ):
                with self.subTest(path=path.name, fmt=fmt):
                    res = run_cmd(
                        HOTLIST_SCRIPT, "--profile", str(path), "--format", fmt, "--vram-slots", "1"
                    )
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn("error:", res.stderr)

            missing = Path(tmp) / "missing.bin"
            res = run_cmd(HOTLIST_SCRIPT, "--profile", str(missing), "--vram-slots", "1")
            self.assertNotEqual(res.returncode, 0)
            res = run_cmd(HOTLIST_SCRIPT, "--profile", str(text_path), "--vram-slots", "0")
            self.assertNotEqual(res.returncode, 0)
            res = run_cmd(HOTLIST_SCRIPT, "--profile", str(text_path), "--vram-slots", "-2")
            self.assertNotEqual(res.returncode, 0)
            res = run_cmd(HOTLIST_SCRIPT, "--profile", str(text_path))
            self.assertNotEqual(res.returncode, 0)

            original = strp_path.read_bytes()
            res = run_cmd(
                HOTLIST_SCRIPT,
                "--profile", str(strp_path),
                "--vram-slots", "1",
                "--out-hotlist", str(strp_path),
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(strp_path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
