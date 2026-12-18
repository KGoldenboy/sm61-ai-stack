#!/usr/bin/env python3
"""CPU-only tests for steering pair configs, builder, and vector dry-run."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs" / "steering"
BUILD_SCRIPT = ROOT / "scripts" / "steering-build-pairs.py"
RUN_SCRIPT = ROOT / "scripts" / "run-steering-vector.sh"


def run_cmd(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=False,
        env=env,
        cwd=str(ROOT),
    )


def valid_fixture() -> dict:
    return {
        "name": "fixture",
        "description": "synthetic fixture for tests",
        "recommended_layers": [8, 24],
        "pairs": [
            {"pos": f"pos prompt {i}", "neg": f"neg prompt {i}"}
            for i in range(1, 25)
        ],
    }


class SteeringConfigTests(unittest.TestCase):
    def test_configs_follow_schema(self) -> None:
        for name in ("prompts_concise.json", "prompts_direct.json"):
            with self.subTest(config=name):
                data = json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))
                self.assertEqual(
                    set(data), {"name", "description", "recommended_layers", "pairs"}
                )
                self.assertIsInstance(data["name"], str)
                self.assertTrue(data["name"].strip())
                self.assertIsInstance(data["description"], str)
                self.assertTrue(data["description"].strip())

                layers = data["recommended_layers"]
                self.assertIsInstance(layers, list)
                self.assertEqual(len(layers), 2)
                self.assertTrue(all(type(x) is int for x in layers))
                self.assertGreaterEqual(layers[0], 1)
                self.assertLess(layers[0], layers[1])

                pairs = data["pairs"]
                self.assertIsInstance(pairs, list)
                self.assertGreaterEqual(len(pairs), 24)
                self.assertLessEqual(len(pairs), 32)

                seen: set[tuple[str, str]] = set()
                for i, pair in enumerate(pairs):
                    self.assertEqual(set(pair), {"pos", "neg"}, msg=f"pairs[{i}]")
                    for key in ("pos", "neg"):
                        value = pair[key]
                        self.assertIsInstance(value, str)
                        self.assertTrue(value.strip(), msg=f"pairs[{i}].{key} empty")
                        self.assertNotIn("\n", value, msg=f"pairs[{i}].{key}")
                        self.assertNotIn("\r", value, msg=f"pairs[{i}].{key}")
                    key_pair = (pair["pos"].strip(), pair["neg"].strip())
                    self.assertNotIn(key_pair, seen, msg=f"duplicate pairs[{i}]")
                    seen.add(key_pair)


class BuildPairsTests(unittest.TestCase):
    def _write_json(self, directory: Path, data: object) -> Path:
        path = directory / "pairs.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def _run_build(self, infile: Path, tmp: Path) -> subprocess.CompletedProcess:
        return run_cmd(
            [
                sys.executable,
                str(BUILD_SCRIPT),
                "--in",
                str(infile),
                "--out-pos",
                str(tmp / "out" / "pos.txt"),
                "--out-neg",
                str(tmp / "out" / "neg.txt"),
            ]
        )

    def test_build_emits_equal_lines_exact_mapping(self) -> None:
        data = valid_fixture()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            infile = self._write_json(tmp, data)
            result = self._run_build(infile, tmp)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            pos_text = (tmp / "out" / "pos.txt").read_text(encoding="utf-8")
            neg_text = (tmp / "out" / "neg.txt").read_text(encoding="utf-8")
            pos_lines = pos_text.splitlines()
            neg_lines = neg_text.splitlines()
            self.assertEqual(len(pos_lines), len(data["pairs"]))
            self.assertEqual(len(neg_lines), len(data["pairs"]))
            self.assertEqual(pos_lines, [p["pos"] for p in data["pairs"]])
            self.assertEqual(neg_lines, [p["neg"] for p in data["pairs"]])
            self.assertTrue(pos_text.endswith("\n"))
            self.assertTrue(neg_text.endswith("\n"))

    def test_repo_configs_build(self) -> None:
        for name in ("prompts_concise.json", "prompts_direct.json"):
            with self.subTest(config=name), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                result = run_cmd(
                    [
                        sys.executable,
                        str(BUILD_SCRIPT),
                        "--in",
                        str(CONFIG_DIR / name),
                        "--out-pos",
                        str(tmp / "pos.txt"),
                        "--out-neg",
                        str(tmp / "neg.txt"),
                    ]
                )
                self.assertEqual(result.returncode, 0, msg=result.stderr)
                pos_lines = (tmp / "pos.txt").read_text(encoding="utf-8").splitlines()
                neg_lines = (tmp / "neg.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(pos_lines), len(neg_lines))
                self.assertGreaterEqual(len(pos_lines), 24)
                self.assertLessEqual(len(pos_lines), 32)

    def test_malformed_inputs_rejected(self) -> None:
        cases: list[tuple[str, object]] = []

        missing = valid_fixture()
        del missing["description"]
        cases.append(("missing_key", missing))

        dup = valid_fixture()
        dup["pairs"].append(dict(dup["pairs"][0]))
        cases.append(("duplicate_pair", dup))

        newline = valid_fixture()
        newline["pairs"][0]["pos"] = "line one\nline two"
        cases.append(("literal_newline", newline))

        empty = valid_fixture()
        empty["pairs"][0]["neg"] = "   "
        cases.append(("empty_prompt", empty))

        too_few = valid_fixture()
        too_few["pairs"] = too_few["pairs"][:23]
        cases.append(("too_few_pairs", too_few))

        too_many = valid_fixture()
        for i in range(25, 34):
            too_many["pairs"].append({"pos": f"pos prompt {i}", "neg": f"neg prompt {i}"})
        cases.append(("too_many_pairs", too_many))

        bad_layers = valid_fixture()
        bad_layers["recommended_layers"] = [30, 10]
        cases.append(("decreasing_layers", bad_layers))

        for label, data in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                infile = self._write_json(tmp, data)
                result = self._run_build(infile, tmp)
                self.assertNotEqual(result.returncode, 0, msg=label)
                self.assertTrue(result.stderr.strip(), msg=f"{label}: no error text")
                self.assertFalse((tmp / "out" / "pos.txt").exists(), msg=label)
                self.assertFalse((tmp / "out" / "neg.txt").exists(), msg=label)


class RunSteeringVectorTests(unittest.TestCase):
    def _dry_run(
        self, tmp: Path, extra: list[str] | None = None
    ) -> tuple[subprocess.CompletedProcess, Path]:
        out_path = tmp / "artifact.cvec.gguf"
        model_path = tmp / "missing-model.gguf"
        args = [
            str(RUN_SCRIPT),
            "--model",
            str(model_path),
            "--pairs",
            str(CONFIG_DIR / "prompts_concise.json"),
            "--out",
            str(out_path),
            "--dry-run",
        ]
        if extra:
            args.extend(extra)
        env = os.environ.copy()
        env.pop("LLAMA_CVECTOR_GENERATOR", None)
        env["TMPDIR"] = str(tmp)
        return run_cmd(args, env=env), out_path

    def test_dry_run_prints_commands_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            result, out_path = self._dry_run(tmp)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("llama-cvector-generator", result.stdout)
            self.assertIn("--method mean", result.stdout)
            self.assertIn("--positive-file", result.stdout)
            self.assertIn("--negative-file", result.stdout)
            self.assertIn("--control-vector-scaled", result.stdout)
            self.assertIn(f"{out_path}:0.5", result.stdout)
            self.assertIn("--control-vector-layer-range 10 30", result.stdout)
            self.assertNotIn("syntax error", result.stderr.lower())
            self.assertFalse(out_path.exists())
            kept_lines = [
                line
                for line in result.stdout.splitlines()
                if line.startswith("dry-run prompt files kept for command replay: ")
            ]
            self.assertEqual(len(kept_lines), 1)
            kept_dir = Path(kept_lines[0].split(": ", 1)[1])
            self.assertTrue((kept_dir / "pos.txt").is_file())
            self.assertTrue((kept_dir / "neg.txt").is_file())
            self.assertEqual(len((kept_dir / "pos.txt").read_text().splitlines()), 30)
            self.assertEqual(len((kept_dir / "neg.txt").read_text().splitlines()), 30)
            self.assertIn(str(kept_dir / "pos.txt"), result.stdout)
            self.assertIn(str(kept_dir / "neg.txt"), result.stdout)

    def test_dry_run_custom_layers_and_scale(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            result, out_path = self._dry_run(
                tmp, ["--layers", "5:20", "--scale", "-0.75"]
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("--control-vector-layer-range 5 20", result.stdout)
            self.assertIn(f"{out_path}:-0.75", result.stdout)
            self.assertFalse(out_path.exists())

    def test_rejects_colon_in_output_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            result = run_cmd(
                [
                    str(RUN_SCRIPT),
                    "--model",
                    str(tmp / "missing.gguf"),
                    "--pairs",
                    str(CONFIG_DIR / "prompts_concise.json"),
                    "--out",
                    str(tmp / "bad:name.gguf"),
                    "--dry-run",
                ]
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(":", result.stderr)


if __name__ == "__main__":
    unittest.main()
