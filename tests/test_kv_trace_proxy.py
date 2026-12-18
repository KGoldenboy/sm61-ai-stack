#!/usr/bin/env python3
"""CPU-only tests for scripts/kv-trace-proxy.py and scripts/kv-trace-report.py."""
from __future__ import annotations

import contextlib
import http.client
import importlib.util
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
PROXY_SCRIPT = ROOT / "scripts" / "kv-trace-proxy.py"
REPORT_SCRIPT = ROOT / "scripts" / "kv-trace-report.py"

OPENAI_SSE_FIRST = b'data: {"id":"chatcmpl-mock","choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n'
OPENAI_SSE_REST = (
    b'data: {"id":"chatcmpl-mock","choices":[{"index":0,"delta":{"content":" world"}}],'
    b'"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":42}},'
    b'"timings":{"prompt_ms":123.5,"predicted_per_second":55.5}}\n\n'
    b"data: [DONE]\n\n"
)
OPENAI_SSE_BODY = OPENAI_SSE_FIRST + OPENAI_SSE_REST

ANTHROPIC_SSE_FIRST = (
    b"event: message_start\n"
    b'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
    b'"usage":{"input_tokens":10,"cache_read_input_tokens":77,"output_tokens":1}}}\n\n'
)
ANTHROPIC_SSE_REST = (
    b"event: message_delta\n"
    b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    b'"usage":{"cache_read_input_tokens":77,"output_tokens":5},'
    b'"timings":{"prompt_ms":88.5,"predicted_per_second":42.0}}\n\n'
    b"event: message_stop\n"
    b'data: {"type":"message_stop"}\n\n'
)
ANTHROPIC_SSE_BODY = ANTHROPIC_SSE_FIRST + ANTHROPIC_SSE_REST


def openai_nonstream_response(model):
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 13},
        },
        "timings": {"prompt_ms": 10.5, "predicted_per_second": 30.0},
    }


def anthropic_nonstream_response(model):
    return {
        "id": "msg_mock",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 77, "output_tokens": 5},
        "timings": {"prompt_ms": 88.5, "predicted_per_second": 42.0},
    }


class MockUpstreamServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address):
        super().__init__(address, MockUpstreamHandler)
        self.requests = []
        self.lock = threading.Lock()
        self.gates = {}

    def add_gate(self, name):
        gate = threading.Event()
        with self.lock:
            self.gates[name] = gate
        return gate

    def clear_gates(self):
        with self.lock:
            self.gates = {}

    def release_all(self):
        with self.lock:
            gates = list(self.gates.values())
        for gate in gates:
            gate.set()


class MockUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _read_body(self):
        length = self.headers.get("Content-Length")
        if not length:
            return b""
        return self.rfile.read(int(length))

    def _record(self, body):
        entry = {
            "method": self.command,
            "path": self.path,
            "headers": {key.lower(): value for key, value in self.headers.items()},
            "body": body,
        }
        with self.server.lock:
            self.server.requests.append(entry)
        return entry

    def _send_json(self, status, payload):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()
        self.close_connection = True

    def _send_sse(self, first, rest, headers_lower):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(first)
            self.wfile.flush()
            gate_name = headers_lower.get("x-mock-gate")
            if gate_name:
                gate = self.server.gates.get(gate_name)
                if gate is not None:
                    gate.wait(timeout=5)
                for index in range(0, len(rest), 16):
                    self.wfile.write(rest[index : index + 16])
                    self.wfile.flush()
                return
            self.wfile.write(rest)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self):
        self._record(b"")
        path = urlsplit(self.path).path
        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [], "path": self.path})
        elif path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_HEAD(self):
        self._record(b"")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def do_OPTIONS(self):
        self._record(b"")
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def do_POST(self):
        body = self._read_body()
        self._record(body)
        path = urlsplit(self.path).path
        headers_lower = {key.lower(): value for key, value in self.headers.items()}
        forced_status = headers_lower.get("x-mock-status")
        if forced_status:
            try:
                status = int(forced_status)
            except ValueError:
                status = 502
            self._send_json(status, {"error": "mock upstream failure"})
            return
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        accept = headers_lower.get("accept", "")
        if path == "/v1/messages":
            if payload.get("stream") is True or "text/event-stream" in accept:
                self._send_sse(ANTHROPIC_SSE_FIRST, ANTHROPIC_SSE_REST, headers_lower)
            else:
                self._send_json(200, anthropic_nonstream_response(payload.get("model")))
            return
        if path == "/v1/chat/completions":
            if payload.get("stream") is True or "text/event-stream" in accept:
                self._send_sse(OPENAI_SSE_FIRST, OPENAI_SSE_REST, headers_lower)
            else:
                self._send_json(200, openai_nonstream_response(payload.get("model")))
            return
        if path == "/v1/embeddings":
            self._send_json(200, {"object": "list", "data": [], "model": payload.get("model")})
            return
        self._send_json(404, {"error": "not found"})


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def load_proxy_module():
    spec = importlib.util.spec_from_file_location("kv_trace_proxy_under_test", PROXY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_records(log_path, session_id=None):
    records = []
    if not os.path.exists(log_path):
        return records
    with open(log_path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if session_id is None or record.get("session_id") == session_id:
                records.append(record)
    return records


class ProxyHandle(dict):
    """Dict that exposes live proxy stdout/stderr before process shutdown."""

    def __getitem__(self, key):
        if key in ("stdout", "stderr"):
            final_key = "_final_" + key
            if self.get(final_key) is not None:
                return self.get(final_key) or ""
            path = self.get(key + "_path")
            if path and os.path.exists(path):
                try:
                    with open(path, encoding="utf-8", errors="replace") as handle:
                        return handle.read()
                except OSError:
                    return ""
            return ""
        return super().__getitem__(key)


class KVTraceProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proxy_module = load_proxy_module()
        cls.mock = MockUpstreamServer(("127.0.0.1", 0))
        cls.mock_port = cls.mock.server_address[1]
        cls.mock_thread = threading.Thread(
            target=cls.mock.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        cls.mock_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.mock.release_all()
        cls.mock.shutdown()
        cls.mock.server_close()
        cls.mock_thread.join(timeout=5)

    def setUp(self):
        self.mock.release_all()
        self.mock.clear_gates()
        with self.mock.lock:
            self.mock.requests.clear()

    def tearDown(self):
        self.mock.release_all()

    def _wait_port(self, port, proc, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise AssertionError(f"proxy exited early with code {proc.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.02)
        raise AssertionError("proxy did not start listening in time")

    @contextlib.contextmanager
    def proxy_process(self, extra_args=None):
        port = free_port()
        tmpdir = tempfile.mkdtemp(prefix="kv-trace-test-")
        log_path = os.path.join(tmpdir, "trace.jsonl")
        stdout_path = os.path.join(tmpdir, "proxy.stdout")
        stderr_path = os.path.join(tmpdir, "proxy.stderr")
        cmd = [
            sys.executable,
            str(PROXY_SCRIPT),
            "--listen",
            f"127.0.0.1:{port}",
            "--upstream",
            f"http://127.0.0.1:{self.mock_port}/",
            "--log",
            log_path,
        ]
        if extra_args:
            cmd.extend(extra_args)
        stdout_fp = open(stdout_path, "w", encoding="utf-8")
        stderr_fp = open(stderr_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=stdout_fp, stderr=stderr_fp, text=True)
        handle = ProxyHandle(
            {
                "port": port,
                "log": log_path,
                "proc": proc,
                "stdout_path": stdout_path,
                "stderr_path": stderr_path,
                "_final_stdout": None,
                "_final_stderr": None,
                "dir": tmpdir,
            }
        )
        try:
            self._wait_port(port, proc)
            yield handle
        finally:
            self.mock.release_all()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            stdout_fp.close()
            stderr_fp.close()
            with open(stdout_path, encoding="utf-8", errors="replace") as fp:
                handle["_final_stdout"] = fp.read()
            with open(stderr_path, encoding="utf-8", errors="replace") as fp:
                handle["_final_stderr"] = fp.read()
            shutil.rmtree(tmpdir, ignore_errors=True)

    def request_json(self, port, method, path, payload=None, headers=None, timeout=10):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request_headers = {}
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=request_headers)
            resp = conn.getresponse()
            data = resp.read()
            response_headers = {key.lower(): value for key, value in resp.getheaders()}
            return resp.status, response_headers, data
        finally:
            conn.close()

    def mock_requests_for(self, path):
        with self.mock.lock:
            return [entry for entry in self.mock.requests if urlsplit(entry["path"]).path == path]

    def test_classify_cache_decision_all_reasons(self):
        classify = self.proxy_module.classify_cache_decision
        normalize = self.proxy_module.normalize_request
        approx_tokens = self.proxy_module.approx_tokens

        base_payload = {
            "model": "m1",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hello"},
            ],
        }
        prev = normalize(base_payload)

        cold = classify(None, prev)
        self.assertEqual(cold["memory_miss_reason"], "cold_session")
        self.assertEqual(cold["live_tokens_before"], 0)
        self.assertEqual(cold["live_prompt_common"], 0)
        self.assertEqual(cold["prefix_hit_ratio"], 0.0)

        switched = normalize({**base_payload, "model": "m2"})
        decision = classify(prev, switched)
        self.assertEqual(decision["memory_miss_reason"], "model_switched")
        self.assertEqual(decision["live_tokens_before"], prev["total_tokens"])
        self.assertEqual(decision["live_prompt_common"], 0)

        mutated = normalize(
            {
                **base_payload,
                "messages": [
                    {"role": "system", "content": "A different system prompt."},
                    {"role": "user", "content": "hello"},
                ],
            }
        )
        decision = classify(prev, mutated)
        self.assertEqual(decision["memory_miss_reason"], "system_mutated")
        self.assertEqual(decision["live_prompt_common"], 0)
        self.assertEqual(decision["prefix_hit_ratio"], 0.0)

        tools_a = normalize({**base_payload, "tools": [{"name": "lookup"}, {"name": "search"}]})
        tools_ab = normalize(
            {**base_payload, "tools": [{"name": "search"}, {"name": "lookup"}]}
        )
        decision = classify(tools_a, tools_ab)
        self.assertEqual(decision["memory_miss_reason"], "tools_changed")
        self.assertEqual(decision["live_tokens_before"], tools_a["total_tokens"])
        self.assertEqual(decision["live_prompt_common"], tools_a["system_tokens"])
        self.assertEqual(decision["live_prompt_common"], approx_tokens("You are helpful."))
        expected_ratio = round(tools_a["system_tokens"] / max(1, tools_ab["total_tokens"]), 4)
        self.assertEqual(decision["prefix_hit_ratio"], expected_ratio)

        prev_convo = normalize(
            {
                "model": "m1",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "answer one"},
                ],
            }
        )
        cur_convo = normalize(
            {
                "model": "m1",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "answer one"},
                    {"role": "user", "content": "second"},
                ],
            }
        )
        decision = classify(prev_convo, cur_convo)
        self.assertEqual(decision["memory_miss_reason"], "hit")
        self.assertEqual(decision["live_tokens_before"], prev_convo["total_tokens"])
        self.assertEqual(decision["live_prompt_common"], prev_convo["total_tokens"])
        self.assertEqual(
            decision["prefix_hit_ratio"],
            round(prev_convo["total_tokens"] / max(1, cur_convo["total_tokens"]), 4),
        )

        long_messages = []
        for index in range(8):
            role = "user" if index % 2 == 0 else "assistant"
            long_messages.append({"role": role, "content": f"message {index} " + "x" * 500})
        prev_long = normalize({"model": "m1", "messages": long_messages})
        truncated = normalize({"model": "m1", "messages": long_messages[:2]})
        decision = classify(prev_long, truncated)
        self.assertEqual(decision["memory_miss_reason"], "history_truncated")
        self.assertEqual(decision["live_tokens_before"], prev_long["total_tokens"])
        self.assertLess(decision["live_prompt_common"], prev_long["total_tokens"] * 0.9)

        edited_messages = [dict(message) for message in long_messages[:4]]
        edited_messages[1]["content"] = "edited middle turn " + "y" * 500
        prev_four = normalize({"model": "m1", "messages": long_messages[:4]})
        edited = normalize({"model": "m1", "messages": edited_messages})
        decision = classify(prev_four, edited)
        self.assertEqual(decision["memory_miss_reason"], "middle_edited")
        self.assertEqual(decision["live_prompt_common"], prev_four["system_tokens"] + prev_four["msg_tokens"][0])
        self.assertEqual(
            decision["prefix_hit_ratio"],
            round(decision["live_prompt_common"] / max(1, edited["total_tokens"]), 4),
        )

    def test_sequential_cache_reasons_and_stream_metrics(self):
        session = "sess-seq"
        system_one = "You are a helpful KV cache test assistant."
        system_two = "You are a different system prompt for cache tests."
        model = "qwen4"
        turn1_messages = [
            {"role": "system", "content": system_one},
            {"role": "user", "content": "first question"},
        ]
        turn2_messages = turn1_messages + [
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
        ]
        turns = [
            ({"model": model, "stream": True, "messages": turn1_messages}, "cold_session"),
            ({"model": model, "stream": True, "messages": turn2_messages}, "hit"),
            (
                {
                    "model": model,
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": system_two},
                        {"role": "user", "content": "second question"},
                    ],
                },
                "system_mutated",
            ),
            (
                {
                    "model": model,
                    "stream": True,
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "lookup", "parameters": {"type": "object"}},
                        }
                    ],
                    "messages": [
                        {"role": "system", "content": system_two},
                        {"role": "user", "content": "second question"},
                    ],
                },
                "tools_changed",
            ),
            (
                {
                    "model": "qwen4-alt",
                    "stream": True,
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "lookup", "parameters": {"type": "object"}},
                        }
                    ],
                    "messages": [
                        {"role": "system", "content": system_two},
                        {"role": "user", "content": "second question"},
                    ],
                },
                "model_switched",
            ),
        ]

        with self.proxy_process() as handle:
            for payload, _expected in turns:
                status, headers, body = self.request_json(
                    handle["port"],
                    "POST",
                    "/v1/chat/completions",
                    payload,
                    headers={"x-session-id": session, "Accept": "text/event-stream"},
                )
                self.assertEqual(status, 200)
                self.assertEqual(body, OPENAI_SSE_BODY)
                self.assertNotIn("content-length", headers)
                self.assertIn("no-cache", headers.get("cache-control", ""))
                self.assertEqual(headers.get("connection"), "close")

            records = read_records(handle["log"], session)
            self.assertEqual(len(records), len(turns))
            self.assertEqual(
                [record["memory_miss_reason"] for record in records],
                [expected for _, expected in turns],
            )
            for record in records:
                self.assertEqual(record["endpoint"], "/v1/chat/completions")
                self.assertTrue(record["stream"])
                self.assertEqual(record["upstream_status"], 200)
                self.assertEqual(record["cached_tokens"], 42)
                self.assertEqual(record["prompt_ms"], 123.5)
                self.assertEqual(record["predicted_per_second"], 55.5)
                self.assertGreater(record["total_tokens"], 0)
                self.assertGreaterEqual(record["latency_ms"], 0.0)
                self.assertIsInstance(record["ts"], (int, float))

            self.assertEqual(records[0]["live_tokens_before"], 0)
            self.assertEqual(records[0]["live_prompt_common"], 0)
            self.assertEqual(records[0]["prefix_hit_ratio"], 0.0)
            self.assertEqual(records[1]["live_tokens_before"], records[0]["total_tokens"])
            self.assertEqual(records[1]["live_prompt_common"], records[0]["total_tokens"])
            self.assertEqual(
                records[1]["prefix_hit_ratio"],
                round(records[1]["live_prompt_common"] / records[1]["total_tokens"], 4),
            )
            self.assertEqual(records[2]["live_tokens_before"], records[1]["total_tokens"])
            self.assertEqual(records[2]["live_prompt_common"], 0)
            self.assertEqual(records[2]["prefix_hit_ratio"], 0.0)
            self.assertEqual(records[3]["live_tokens_before"], records[2]["total_tokens"])
            self.assertEqual(
                records[3]["live_prompt_common"], self.proxy_module.approx_tokens(system_two)
            )
            self.assertEqual(
                records[3]["prefix_hit_ratio"],
                round(records[3]["live_prompt_common"] / records[3]["total_tokens"], 4),
            )
            self.assertEqual(records[4]["memory_miss_reason"], "model_switched")
            self.assertEqual(records[4]["model"], "qwen4-alt")
            self.assertEqual(records[4]["live_tokens_before"], records[3]["total_tokens"])
            self.assertEqual(records[4]["live_prompt_common"], 0)

            recorded = self.mock_requests_for("/v1/chat/completions")
            self.assertEqual(len(recorded), len(turns))
            self.assertEqual(recorded[0]["headers"].get("x-session-id"), session)
        self.assertIn("listening", handle["stdout"])
        self.assertNotIn("Traceback", handle["stderr"])

    def test_anthropic_stream_and_nonstream_metrics(self):
        with self.proxy_process() as handle:
            stream_payload = {
                "model": "claude-qwen",
                "max_tokens": 32,
                "system": "Be brief.",
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
            }
            status, headers, body = self.request_json(
                handle["port"],
                "POST",
                "/v1/messages",
                stream_payload,
                headers={
                    "x-session-id": "sess-anth-stream",
                    "anthropic-version": "2023-06-01",
                    "x-api-key": "test-key",
                    "Accept": "text/event-stream",
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(body, ANTHROPIC_SSE_BODY)
            self.assertNotIn("content-length", headers)
            self.assertIn("no-cache", headers.get("cache-control", ""))

            nonstream_payload = {
                "model": "claude-qwen",
                "max_tokens": 32,
                "system": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}],
                "stream": False,
                "messages": [{"role": "user", "content": "Hello"}],
            }
            status, headers, body = self.request_json(
                handle["port"],
                "POST",
                "/v1/messages",
                nonstream_payload,
                headers={"x-session-id": "sess-anth-json", "anthropic-version": "2023-06-01"},
            )
            expected = json.dumps(anthropic_nonstream_response("claude-qwen")).encode("utf-8")
            self.assertEqual(status, 200)
            self.assertEqual(body, expected)
            self.assertEqual(headers.get("content-length"), str(len(expected)))

            recorded = self.mock_requests_for("/v1/messages")
            self.assertEqual(len(recorded), 2)
            self.assertEqual(recorded[0]["headers"].get("anthropic-version"), "2023-06-01")
            self.assertEqual(recorded[0]["headers"].get("x-api-key"), "test-key")

            stream_records = read_records(handle["log"], "sess-anth-stream")
            self.assertEqual(len(stream_records), 1)
            stream_record = stream_records[0]
            self.assertEqual(stream_record["endpoint"], "/v1/messages")
            self.assertEqual(stream_record["model"], "claude-qwen")
            self.assertTrue(stream_record["stream"])
            self.assertEqual(stream_record["memory_miss_reason"], "cold_session")
            self.assertEqual(stream_record["cached_tokens"], 77)
            self.assertEqual(stream_record["prompt_ms"], 88.5)
            self.assertEqual(stream_record["predicted_per_second"], 42.0)
            self.assertEqual(stream_record["upstream_status"], 200)
            self.assertGreater(stream_record["total_tokens"], 0)

            nonstream_records = read_records(handle["log"], "sess-anth-json")
            self.assertEqual(len(nonstream_records), 1)
            nonstream_record = nonstream_records[0]
            self.assertFalse(nonstream_record["stream"])
            self.assertEqual(nonstream_record["memory_miss_reason"], "cold_session")
            self.assertEqual(nonstream_record["cached_tokens"], 77)
            self.assertEqual(nonstream_record["prompt_ms"], 88.5)
            self.assertEqual(nonstream_record["predicted_per_second"], 42.0)
            self.assertEqual(nonstream_record["upstream_status"], 200)
            self.assertGreater(nonstream_record["total_tokens"], 0)
            self.assertNotIn("Traceback", handle["stderr"])

    def test_nonstream_json_passthrough_and_head_options(self):
        with self.proxy_process() as handle:
            chat_payload = {
                "model": "qwen4",
                "stream": False,
                "messages": [{"role": "user", "content": "hello non-stream"}],
            }
            status, headers, body = self.request_json(
                handle["port"],
                "POST",
                "/v1/chat/completions",
                chat_payload,
                headers={"x-session-id": "sess-nonstream"},
            )
            expected = json.dumps(openai_nonstream_response("qwen4")).encode("utf-8")
            self.assertEqual(status, 200)
            self.assertEqual(body, expected)
            self.assertEqual(headers.get("content-length"), str(len(expected)))
            self.assertEqual(headers.get("content-type"), "application/json")
            record = read_records(handle["log"], "sess-nonstream")[0]
            self.assertFalse(record["stream"])
            self.assertEqual(record["memory_miss_reason"], "cold_session")
            self.assertEqual(record["cached_tokens"], 13)
            self.assertEqual(record["prompt_ms"], 10.5)
            self.assertEqual(record["predicted_per_second"], 30.0)
            self.assertEqual(record["upstream_status"], 200)
            self.assertGreater(record["total_tokens"], 0)

            status, headers, body = self.request_json(
                handle["port"], "GET", "/v1/models?verbose=1", headers={"x-session-id": "sess-pass"}
            )
            expected_models = json.dumps({"object": "list", "data": [], "path": "/v1/models?verbose=1"}).encode(
                "utf-8"
            )
            self.assertEqual(status, 200)
            self.assertEqual(body, expected_models)
            self.assertEqual(headers.get("content-length"), str(len(expected_models)))
            pass_record = read_records(handle["log"], "sess-pass")[0]
            self.assertEqual(pass_record["memory_miss_reason"], "passthrough")
            self.assertEqual(pass_record["endpoint"], "/v1/models")
            self.assertEqual(pass_record["model"], "")
            self.assertEqual(pass_record["total_tokens"], 0)
            self.assertEqual(pass_record["live_tokens_before"], 0)
            self.assertEqual(pass_record["live_prompt_common"], 0)
            self.assertEqual(pass_record["prefix_hit_ratio"], 0.0)
            self.assertFalse(pass_record["stream"])
            self.assertIsNone(pass_record["cached_tokens"])
            self.assertIsNone(pass_record["prompt_ms"])
            self.assertIsNone(pass_record["predicted_per_second"])
            self.assertEqual(pass_record["upstream_status"], 200)
            get_requests = [entry for entry in self.mock_requests_for("/v1/models") if entry["method"] == "GET"]
            self.assertEqual(get_requests[-1]["path"], "/v1/models?verbose=1")

            status, headers, body = self.request_json(
                handle["port"], "HEAD", "/health", headers={"x-session-id": "sess-head"}
            )
            self.assertEqual(status, 200)
            self.assertEqual(body, b"")
            self.assertEqual(headers.get("content-length"), "2")
            head_record = read_records(handle["log"], "sess-head")[0]
            self.assertEqual(head_record["memory_miss_reason"], "passthrough")
            self.assertEqual(head_record["endpoint"], "/health")
            self.assertEqual(head_record["upstream_status"], 200)

            status, headers, body = self.request_json(
                handle["port"], "OPTIONS", "/v1/models", headers={"x-session-id": "sess-options"}
            )
            self.assertEqual(status, 200)
            self.assertEqual(body, b"")
            options_record = read_records(handle["log"], "sess-options")[0]
            self.assertEqual(options_record["memory_miss_reason"], "passthrough")
            self.assertEqual(options_record["endpoint"], "/v1/models")
            self.assertEqual(options_record["upstream_status"], 200)

            self.assertNotIn("Traceback", handle["stderr"])

        session = "sess-state-pass"
        with self.proxy_process() as handle:
            first_payload = {
                "model": "qwen4",
                "stream": False,
                "messages": [{"role": "user", "content": "remember me"}],
            }
            status, _, _ = self.request_json(
                handle["port"], "POST", "/v1/chat/completions", first_payload, headers={"x-session-id": session}
            )
            self.assertEqual(status, 200)
            status, _, _ = self.request_json(
                handle["port"], "GET", "/v1/models", headers={"x-session-id": session}
            )
            self.assertEqual(status, 200)
            second_payload = {
                "model": "qwen4",
                "stream": False,
                "messages": [
                    {"role": "user", "content": "remember me"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "next"},
                ],
            }
            status, _, _ = self.request_json(
                handle["port"], "POST", "/v1/chat/completions", second_payload, headers={"x-session-id": session}
            )
            self.assertEqual(status, 200)
            records = read_records(handle["log"], session)
            self.assertEqual(
                [record["memory_miss_reason"] for record in records],
                ["cold_session", "passthrough", "hit"],
            )
            self.assertEqual(records[2]["live_tokens_before"], records[0]["total_tokens"])

    def test_upstream_failure_does_not_advance_session_state(self):
        session = "sess-upstream-failure"
        payload_a = {
            "model": "qwen4",
            "stream": False,
            "messages": [
                {"role": "system", "content": "System A"},
                {"role": "user", "content": "remember this"},
            ],
        }
        payload_b = {
            "model": "qwen4",
            "stream": False,
            "messages": [
                {"role": "system", "content": "System B"},
                {"role": "user", "content": "remember this"},
            ],
        }
        with self.proxy_process() as handle:
            status, _, _ = self.request_json(
                handle["port"], "POST", "/v1/chat/completions", payload_a,
                headers={"x-session-id": session},
            )
            self.assertEqual(status, 200)
            status, _, _ = self.request_json(
                handle["port"], "POST", "/v1/chat/completions", payload_b,
                headers={"x-session-id": session, "x-mock-status": "502"},
            )
            self.assertEqual(status, 502)
            status, _, _ = self.request_json(
                handle["port"], "POST", "/v1/chat/completions", payload_b,
                headers={"x-session-id": session},
            )
            self.assertEqual(status, 200)
            records = read_records(handle["log"], session)
            self.assertEqual([record["memory_miss_reason"] for record in records],
                             ["cold_session", "system_mutated", "system_mutated"])
            self.assertEqual([record["upstream_status"] for record in records], [200, 502, 200])
            self.assertNotIn("Traceback", handle["stderr"])

    def test_chunked_request_body_supported(self):
        raw = json.dumps(
            {
                "model": "qwen4",
                "stream": False,
                "messages": [{"role": "user", "content": "chunked client request"}],
            }
        ).encode("utf-8")
        with self.proxy_process() as handle:
            conn = http.client.HTTPConnection("127.0.0.1", handle["port"], timeout=5)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=[raw[:17], raw[17:53], raw[53:]],
                    headers={
                        "Content-Type": "application/json",
                        "x-session-id": "sess-chunked-request",
                    },
                    encode_chunked=True,
                )
                resp = conn.getresponse()
                response_body = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(
                    response_body, json.dumps(openai_nonstream_response("qwen4")).encode("utf-8")
                )
            finally:
                conn.close()
            recorded = self.mock_requests_for("/v1/chat/completions")
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0]["body"], raw)
            self.assertEqual(recorded[0]["headers"].get("content-length"), str(len(raw)))
            self.assertNotIn("transfer-encoding", recorded[0]["headers"])
            records = read_records(handle["log"], "sess-chunked-request")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["memory_miss_reason"], "cold_session")
            self.assertEqual(records[0]["upstream_status"], 200)
            self.assertNotIn("Traceback", handle["stderr"])

    def test_metric_extractor_only_reads_usage_and_timings_paths(self):
        extractor = self.proxy_module.MetricExtractor()
        extractor.consume_json_bytes(
            json.dumps(
                {
                    "debug": {
                        "usage": {"prompt_tokens_details": {"cached_tokens": 999}},
                        "timings": {"prompt_ms": 999.0, "predicted_per_second": 999.0},
                    },
                    "message": {"debug": {"usage": {"cached_tokens": 888}}},
                }
            ).encode("utf-8")
        )
        self.assertIsNone(extractor.cached_tokens)
        self.assertIsNone(extractor.prompt_ms)
        self.assertIsNone(extractor.predicted_per_second)

        extractor.consume_json_bytes(
            json.dumps(
                {
                    "message": {"usage": {"cache_read_input_tokens": 77}},
                    "usage": {"prompt_tokens_details": {"cached_tokens": 13}},
                    "timings": {"prompt_ms": 12.5, "predicted_per_second": 40.0},
                }
            ).encode("utf-8")
        )
        self.assertEqual(extractor.cached_tokens, 13)
        self.assertEqual(extractor.prompt_ms, 12.5)
        self.assertEqual(extractor.predicted_per_second, 40.0)

    def test_incremental_streaming_not_buffered(self):
        gate = self.mock.add_gate("gate-incremental")
        with self.proxy_process() as handle:
            payload = {
                "model": "qwen4",
                "stream": True,
                "messages": [{"role": "user", "content": "stream incrementally"}],
            }
            body = json.dumps(payload).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", handle["port"], timeout=3)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                        "x-session-id": "sess-incremental",
                        "x-mock-gate": "gate-incremental",
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIsNone(resp.getheader("Content-Length"))
                self.assertIn("no-cache", (resp.getheader("Cache-Control") or ""))
                first = resp.read1(4096)
                self.assertTrue(first)
                self.assertEqual(first, OPENAI_SSE_FIRST)
                self.assertFalse(gate.is_set())
                gate.set()
                remainder = bytearray()
                while True:
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    remainder.extend(chunk)
                self.assertEqual(first + bytes(remainder), OPENAI_SSE_BODY)
            finally:
                conn.close()

            records = read_records(handle["log"], "sess-incremental")
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["memory_miss_reason"], "cold_session")
            self.assertEqual(record["cached_tokens"], 42)
            self.assertEqual(record["prompt_ms"], 123.5)
            self.assertEqual(record["predicted_per_second"], 55.5)
            self.assertEqual(record["upstream_status"], 200)
            self.assertNotIn("Traceback", handle["stderr"])

    def test_client_disconnect_mid_stream_graceful(self):
        gate = self.mock.add_gate("gate-disconnect")
        with self.proxy_process() as handle:
            payload = {
                "model": "qwen4",
                "stream": True,
                "messages": [{"role": "user", "content": "disconnect me"}],
            }
            body = json.dumps(payload).encode("utf-8")
            request = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Accept: text/event-stream\r\n"
                b"x-session-id: sess-disconnect\r\n"
                b"x-mock-gate: gate-disconnect\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
            )
            sock = socket.create_connection(("127.0.0.1", handle["port"]), timeout=3)
            try:
                sock.sendall(request)
                received = b""
                while b"Hello" not in received:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    received += chunk
                self.assertIn(b"Hello", received)
                self.assertNotIn(b"[DONE]", received)
                self.assertFalse(gate.is_set())
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            finally:
                sock.close()
            gate.set()

            deadline = time.monotonic() + 3
            disconnect_records = []
            while time.monotonic() < deadline:
                disconnect_records = read_records(handle["log"], "sess-disconnect")
                if disconnect_records:
                    break
                time.sleep(0.02)
            self.assertEqual(len(disconnect_records), 1)
            self.assertEqual(disconnect_records[0]["upstream_status"], 200)

            retry_payload = {
                "model": "qwen4",
                "stream": False,
                "messages": [{"role": "user", "content": "disconnect me"}],
            }
            status, _, _ = self.request_json(
                handle["port"],
                "POST",
                "/v1/chat/completions",
                retry_payload,
                headers={"x-session-id": "sess-disconnect"},
            )
            self.assertEqual(status, 200)
            retry_records = read_records(handle["log"], "sess-disconnect")
            self.assertEqual(len(retry_records), 2)
            self.assertEqual(retry_records[1]["memory_miss_reason"], "cold_session")

            status, headers, response_body = self.request_json(
                handle["port"],
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4",
                    "stream": False,
                    "messages": [{"role": "user", "content": "after disconnect"}],
                },
                headers={"x-session-id": "sess-after-disconnect"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(response_body, json.dumps(openai_nonstream_response("qwen4")).encode("utf-8"))
            self.assertIsNone(handle["proc"].poll())
            self.assertNotIn("Traceback", handle["stderr"])

    def test_append_concise_suffix(self):
        with self.proxy_process(["--append-concise-suffix", ":concise"]) as handle:
            payload = {
                "model": "qwen4",
                "stream": False,
                "messages": [{"role": "user", "content": "suffix test"}],
            }
            status, headers, body = self.request_json(
                handle["port"], "POST", "/v1/chat/completions", payload, headers={"x-session-id": "sess-suffix"}
            )
            expected = json.dumps(openai_nonstream_response("qwen4:concise")).encode("utf-8")
            self.assertEqual(status, 200)
            self.assertEqual(body, expected)
            self.assertEqual(headers.get("content-length"), str(len(expected)))
            recorded = self.mock_requests_for("/v1/chat/completions")
            self.assertEqual(len(recorded), 1)
            self.assertEqual(json.loads(recorded[0]["body"].decode("utf-8"))["model"], "qwen4:concise")
            self.assertEqual(recorded[0]["headers"].get("content-length"), str(len(recorded[0]["body"])))
            records = read_records(handle["log"], "sess-suffix")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["model"], "qwen4:concise")
            self.assertEqual(records[0]["memory_miss_reason"], "cold_session")

            second_payload = {
                "model": "qwen4:concise",
                "stream": False,
                "messages": [{"role": "user", "content": "suffix test"}],
            }
            status, _, body = self.request_json(
                handle["port"],
                "POST",
                "/v1/chat/completions",
                second_payload,
                headers={"x-session-id": "sess-suffix"},
            )
            self.assertEqual(status, 200)
            second_recorded = self.mock_requests_for("/v1/chat/completions")
            self.assertEqual(len(second_recorded), 2)
            self.assertEqual(json.loads(second_recorded[1]["body"].decode("utf-8"))["model"], "qwen4:concise")
            second_records = read_records(handle["log"], "sess-suffix")
            self.assertEqual(len(second_records), 2)
            self.assertEqual(second_records[1]["model"], "qwen4:concise")
            self.assertEqual(second_records[1]["memory_miss_reason"], "hit")

            embedding_payload = {"model": "embed-model", "input": "hello"}
            raw_embedding = json.dumps(embedding_payload).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", handle["port"], timeout=5)
            try:
                conn.request(
                    "POST",
                    "/v1/embeddings",
                    body=raw_embedding,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Length": str(len(raw_embedding)),
                        "x-session-id": "sess-suffix",
                    },
                )
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 200)
            finally:
                conn.close()
            embedding_requests = self.mock_requests_for("/v1/embeddings")
            self.assertEqual(len(embedding_requests), 1)
            self.assertEqual(embedding_requests[0]["body"], raw_embedding)
            self.assertEqual(json.loads(embedding_requests[0]["body"].decode("utf-8"))["model"], "embed-model")
            all_records = read_records(handle["log"], "sess-suffix")
            self.assertEqual(len(all_records), 3)
            self.assertEqual(all_records[2]["memory_miss_reason"], "passthrough")
            self.assertEqual(all_records[2]["endpoint"], "/v1/embeddings")
            self.assertEqual(all_records[2]["model"], "embed-model")
            self.assertNotIn("Traceback", handle["stderr"])

    def test_report_script_and_invalid_logs(self):
        tmpdir = tempfile.mkdtemp(prefix="kv-trace-report-test-")
        try:
            log1 = os.path.join(tmpdir, "trace1.jsonl")
            log2 = os.path.join(tmpdir, "trace2.jsonl")
            base = {
                "ts": 1766000000.0,
                "endpoint": "/v1/chat/completions",
                "stream": True,
                "live_tokens_before": 0,
                "live_prompt_common": 0,
                "upstream_status": 200,
            }
            records1 = [
                {
                    **base,
                    "session_id": "s1",
                    "model": "model-a",
                    "total_tokens": 100,
                    "prefix_hit_ratio": 0.0,
                    "memory_miss_reason": "cold_session",
                    "cached_tokens": None,
                    "prompt_ms": None,
                    "predicted_per_second": None,
                    "latency_ms": 10.0,
                },
                {
                    **base,
                    "session_id": "s1",
                    "model": "model-a",
                    "total_tokens": 200,
                    "live_tokens_before": 100,
                    "live_prompt_common": 100,
                    "prefix_hit_ratio": 0.5,
                    "memory_miss_reason": "hit",
                    "cached_tokens": 40,
                    "prompt_ms": 100.0,
                    "predicted_per_second": 50.0,
                    "latency_ms": 20.0,
                },
                {
                    **base,
                    "session_id": "s2",
                    "model": "model-a",
                    "total_tokens": 90,
                    "prefix_hit_ratio": 0.0,
                    "memory_miss_reason": "system_mutated",
                    "cached_tokens": None,
                    "prompt_ms": None,
                    "predicted_per_second": None,
                    "latency_ms": 30.0,
                },
                {
                    **base,
                    "session_id": "s2",
                    "model": "model-b",
                    "total_tokens": 120,
                    "live_tokens_before": 90,
                    "live_prompt_common": 30,
                    "prefix_hit_ratio": 0.25,
                    "memory_miss_reason": "tools_changed",
                    "cached_tokens": 5,
                    "prompt_ms": 60.0,
                    "predicted_per_second": 20.0,
                    "latency_ms": 40.0,
                },
            ]
            with open(log1, "w", encoding="utf-8") as handle:
                for record in records1:
                    handle.write(json.dumps(record) + "\n")
                handle.write("\n")
            records2 = [
                {
                    **base,
                    "session_id": "s3",
                    "model": "model-a",
                    "total_tokens": 160,
                    "live_tokens_before": 120,
                    "live_prompt_common": 120,
                    "prefix_hit_ratio": 1.0,
                    "memory_miss_reason": "hit",
                    "cached_tokens": 10,
                    "prompt_ms": 20.0,
                    "predicted_per_second": 60.0,
                    "latency_ms": 5.0,
                }
            ]
            with open(log2, "w", encoding="utf-8") as handle:
                for record in records2:
                    handle.write(json.dumps(record) + "\n")

            result = subprocess.run(
                [sys.executable, str(REPORT_SCRIPT), log1], capture_output=True, text=True, timeout=10
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output = result.stdout
            for expected in (
                "# KV Trace Report",
                "| Total requests | 4 |",
                "| Hit count | 1 |",
                "| Hit rate | 25.00% |",
                "| Mean prefix_hit_ratio | 0.1875 |",
                "| Mean latency_ms | 25.00 |",
                "| Max latency_ms | 40.00 |",
                "| Records with cached_tokens | 2 |",
                "| Mean prompt_ms | 80.00 |",
                "| Mean predicted_per_second | 35.00 |",
                "| cold_session | 1 |",
                "| hit | 1 |",
                "| system_mutated | 1 |",
                "| tools_changed | 1 |",
                "| model-a | 3 | 1 | 0.1667 |",
                "| model-b | 1 | 0 | 0.2500 |",
                "| s1 | 2 | 1 | cold_session=1 |",
                "| s2 | 2 | 0 | system_mutated=1, tools_changed=1 |",
            ):
                self.assertIn(expected, output)

            result_multi = subprocess.run(
                [sys.executable, str(REPORT_SCRIPT), log1, log2],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result_multi.returncode, 0, result_multi.stderr)
            multi_output = result_multi.stdout
            for expected in (
                "| Total requests | 5 |",
                "| Hit count | 2 |",
                "| Hit rate | 40.00% |",
                "| Mean prefix_hit_ratio | 0.3500 |",
                "| Mean latency_ms | 21.00 |",
                "| Max latency_ms | 40.00 |",
                "| Records with cached_tokens | 3 |",
                "| Mean prompt_ms | 60.00 |",
                "| Mean predicted_per_second | 43.33 |",
            ):
                self.assertIn(expected, multi_output)

            missing = subprocess.run(
                [sys.executable, str(REPORT_SCRIPT), os.path.join(tmpdir, "missing.jsonl")],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("cannot read", missing.stderr)

            invalid_log = os.path.join(tmpdir, "invalid.jsonl")
            with open(invalid_log, "w", encoding="utf-8") as handle:
                handle.write("not json\n")
            invalid = subprocess.run(
                [sys.executable, str(REPORT_SCRIPT), invalid_log],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("invalid JSON", invalid.stderr)

            bad_record_log = os.path.join(tmpdir, "bad-record.jsonl")
            with open(bad_record_log, "w", encoding="utf-8") as handle:
                handle.write('{"foo": 1}\n')
            bad_record = subprocess.run(
                [sys.executable, str(REPORT_SCRIPT), bad_record_log],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(bad_record.returncode, 0)
            self.assertIn("memory_miss_reason", bad_record.stderr)

            blank_log = os.path.join(tmpdir, "blank.jsonl")
            with open(blank_log, "w", encoding="utf-8") as handle:
                handle.write("\n\n")
            empty = subprocess.run(
                [sys.executable, str(REPORT_SCRIPT), blank_log],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(empty.returncode, 0)
            self.assertIn("no records", empty.stderr)

            minimal_log = os.path.join(tmpdir, "minimal.jsonl")
            minimal_record = {
                "ts": 1766000000.0,
                "session_id": "cold",
                "endpoint": "/v1/chat/completions",
                "model": "model-z",
                "stream": False,
                "total_tokens": 10,
                "live_tokens_before": 0,
                "live_prompt_common": 0,
                "prefix_hit_ratio": 0.0,
                "memory_miss_reason": "cold_session",
                "cached_tokens": None,
                "prompt_ms": None,
                "predicted_per_second": None,
                "upstream_status": 200,
                "latency_ms": 1.0,
            }
            with open(minimal_log, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(minimal_record) + "\n")
            minimal = subprocess.run(
                [sys.executable, str(REPORT_SCRIPT), minimal_log],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(minimal.returncode, 0, minimal.stderr)
            self.assertIn("| Total requests | 1 |", minimal.stdout)
            self.assertIn("| Records with cached_tokens | 0 |", minimal.stdout)
            self.assertIn("| Mean latency_ms | 1.00 |", minimal.stdout)
            self.assertNotIn("Mean prompt_ms", minimal.stdout)
            self.assertNotIn("Mean predicted_per_second", minimal.stdout)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
