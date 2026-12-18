#!/usr/bin/env python3
"""KV prefix-cache trace proxy for the ds4 -> sm61 port (Scope C).

Forwards OpenAI /v1/chat/completions and Anthropic /v1/messages (streaming
and non-streaming), passes every other path/method through unchanged, and
appends one JSONL cache trace record per request.

Session key fallback order: x-session-id, x-conversation-id, then
"ip:" + first x-forwarded-for address (or the peer address when absent).
Clients without a session header behind the same address share a session.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds4_common import append_jsonl, approx_tokens  # noqa: E402

CHAT_ENDPOINTS = {"/v1/chat/completions", "/v1/messages"}
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
MAX_METRIC_LINE = 1024 * 1024


class RequestBodyError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
    return ""


def normalize_request(payload: dict) -> dict:
    """Extract cache-relevant fields from an OpenAI or Anthropic request."""
    model = payload.get("model") if isinstance(payload.get("model"), str) else ""

    system_parts = []
    sys_field = payload.get("system")
    if sys_field is not None:
        text = _content_text(sys_field)
        if text:
            system_parts.append(text)

    raw_messages = payload.get("messages")
    messages = raw_messages if isinstance(raw_messages, list) else []
    kept_messages = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") in ("system", "developer"):
            text = _content_text(message.get("content"))
            if text:
                system_parts.append(text)
            continue
        kept_messages.append(message)

    system_text = "\n".join(system_parts)
    tools = payload.get("tools")
    tools_canon = "" if tools is None else _canonical_json(tools)

    msg_hashes = []
    msg_tokens = []
    for message in kept_messages:
        canon = _canonical_json(message)
        msg_hashes.append(_sha256(canon))
        msg_tokens.append(approx_tokens(canon))

    system_tokens = approx_tokens(system_text)
    tools_tokens = approx_tokens(tools_canon) if tools_canon else 0
    total_tokens = system_tokens + tools_tokens + sum(msg_tokens)
    return {
        "model": model,
        "system_text": system_text,
        "system_hash": _sha256(system_text),
        "system_tokens": system_tokens,
        "tools_hash": _sha256(tools_canon),
        "tools_tokens": tools_tokens,
        "msg_hashes": msg_hashes,
        "msg_tokens": msg_tokens,
        "total_tokens": total_tokens,
    }


def classify_cache_decision(prev: dict | None, cur: dict) -> dict:
    """Pure cache-decision classifier over normalized request summaries."""
    prev_total = int(prev["total_tokens"]) if prev else 0
    cur_total = int(cur.get("total_tokens", 0))
    result = {
        "live_tokens_before": prev_total,
        "live_prompt_common": 0,
        "prefix_hit_ratio": 0.0,
        "memory_miss_reason": "cold_session",
    }
    if prev is None:
        return result
    if prev.get("model") != cur.get("model"):
        result["memory_miss_reason"] = "model_switched"
        return result
    if prev.get("system_hash") != cur.get("system_hash"):
        result["memory_miss_reason"] = "system_mutated"
        return result
    if prev.get("tools_hash") != cur.get("tools_hash"):
        common = int(prev.get("system_tokens", 0))
        result["memory_miss_reason"] = "tools_changed"
        result["live_prompt_common"] = common
        result["prefix_hit_ratio"] = round(common / max(1, cur_total), 4)
        return result

    prev_hashes = prev.get("msg_hashes") or []
    cur_hashes = cur.get("msg_hashes") or []
    common_msgs = 0
    limit = min(len(prev_hashes), len(cur_hashes))
    while common_msgs < limit and prev_hashes[common_msgs] == cur_hashes[common_msgs]:
        common_msgs += 1

    common = int(cur.get("system_tokens", 0)) + int(cur.get("tools_tokens", 0))
    cur_tokens = cur.get("msg_tokens") or []
    prev_tokens = prev.get("msg_tokens") or []
    for index in range(common_msgs):
        if index < len(cur_tokens):
            common += int(cur_tokens[index])
        elif index < len(prev_tokens):
            common += int(prev_tokens[index])

    if common >= prev_total * 0.9:
        reason = "hit"
    elif len(cur_hashes) < len(prev_hashes):
        reason = "history_truncated"
    else:
        reason = "middle_edited"
    result["memory_miss_reason"] = reason
    result["live_prompt_common"] = common
    result["prefix_hit_ratio"] = round(common / max(1, cur_total), 4)
    return result


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


class MetricExtractor:
    """Incrementally parse backend usage/timings without buffering the stream."""

    def __init__(self):
        self.cached_tokens = None
        self.prompt_ms = None
        self.predicted_per_second = None
        self._line_buf = bytearray()

    def feed(self, data: bytes) -> None:
        if not data:
            return
        self._line_buf.extend(data)
        while True:
            index = self._line_buf.find(b"\n")
            if index < 0:
                break
            line = bytes(self._line_buf[:index])
            del self._line_buf[: index + 1]
            self._parse_line(line)
        if len(self._line_buf) > MAX_METRIC_LINE:
            self._line_buf.clear()

    def finish(self) -> None:
        if self._line_buf:
            self._parse_line(bytes(self._line_buf))
            self._line_buf.clear()

    def _parse_line(self, line: bytes) -> None:
        stripped = line.strip()
        if not stripped.startswith(b"data:"):
            return
        payload = stripped[5:].strip()
        if not payload or payload == b"[DONE]":
            return
        try:
            obj = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return
        self._consume(obj)

    def consume_json_bytes(self, raw: bytes) -> None:
        if not raw:
            return
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            for line in raw.splitlines():
                self._parse_line(line)
            return
        self._consume(obj)

    def _consume_usage(self, usage) -> None:
        if not isinstance(usage, dict):
            return
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and _is_number(details.get("cached_tokens")):
            self.cached_tokens = details["cached_tokens"]
        if _is_number(usage.get("cached_tokens")):
            self.cached_tokens = usage["cached_tokens"]
        if _is_number(usage.get("cache_read_input_tokens")):
            self.cached_tokens = usage["cache_read_input_tokens"]

    def _consume(self, obj) -> None:
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    self._consume(item)
            return
        if not isinstance(obj, dict):
            return
        message = obj.get("message")
        if isinstance(message, dict):
            self._consume_usage(message.get("usage"))
        self._consume_usage(obj.get("usage"))
        timings = obj.get("timings")
        if isinstance(timings, dict):
            if _is_number(timings.get("prompt_ms")):
                self.prompt_ms = timings["prompt_ms"]
            if _is_number(timings.get("predicted_per_second")):
                self.predicted_per_second = timings["predicted_per_second"]


def parse_upstream(url: str) -> dict:
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("upstream must be an http:// or https:// URL")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"invalid upstream port: {exc}") from exc
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    return {
        "scheme": parts.scheme,
        "hostname": parts.hostname,
        "port": port,
        "base_path": parts.path.rstrip("/"),
    }


def parse_listen(value: str) -> tuple[str, int]:
    host, sep, port_text = value.rpartition(":")
    if not sep:
        raise ValueError("listen address must be HOST:PORT")
    host = host or "127.0.0.1"
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError("invalid listen port") from exc
    if port < 0 or port > 65535:
        raise ValueError("listen port out of range")
    return host, port


class KVTraceServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, upstream: dict, log_path: str, suffix: str | None):
        super().__init__(address, KVTraceHandler)
        self.upstream = upstream
        self.log_path = log_path
        self.suffix = suffix or None
        self.sessions: dict[str, dict] = {}
        self.lock = threading.Lock()


class KVTraceHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "kv-trace-proxy"
    sys_version = ""

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def do_PUT(self):
        self._handle()

    def do_PATCH(self):
        self._handle()

    def do_DELETE(self):
        self._handle()

    def do_HEAD(self):
        self._handle()

    def do_OPTIONS(self):
        self._handle()

    def _handle(self):
        self.close_connection = True
        try:
            self._handle_request()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _session_id(self) -> str:
        for header in ("x-session-id", "x-conversation-id"):
            value = self.headers.get(header)
            if value and value.strip():
                return value.strip()
        forwarded = self.headers.get("x-forwarded-for")
        if forwarded and forwarded.strip():
            address = forwarded.split(",")[0].strip()
        else:
            address = self.client_address[0] if self.client_address else "unknown"
        return f"ip:{address}"

    def _read_chunked_body(self) -> bytes:
        chunks: list[bytes] = []
        try:
            while True:
                line = self.rfile.readline(65537)
                if not line or len(line) > 65536:
                    raise RequestBodyError(400, "invalid or incomplete chunked request body")
                size_text = line.split(b";", 1)[0].strip()
                if not size_text or not all(c in b"0123456789abcdefABCDEF" for c in size_text):
                    raise RequestBodyError(400, "invalid chunk size")
                size = int(size_text, 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65537)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                        if len(trailer) > 65536:
                            raise RequestBodyError(400, "chunk trailer too long")
                    return b"".join(chunks)
                data = self.rfile.read(size)
                if len(data) != size:
                    raise RequestBodyError(400, "incomplete chunked request body")
                chunks.append(data)
                if self.rfile.read(2) != b"\r\n":
                    raise RequestBodyError(400, "malformed chunk terminator")
        except OSError as exc:
            raise RequestBodyError(400, "failed to read chunked request body") from exc

    def _read_request_body(self):
        transfer_encoding = self.headers.get("Transfer-Encoding", "")
        tokens = [token.strip().lower() for token in transfer_encoding.split(",") if token.strip()]
        if tokens:
            if tokens != ["chunked"]:
                raise RequestBodyError(400, "unsupported Transfer-Encoding")
            return self._read_chunked_body()
        content_length = self.headers.get("Content-Length")
        if content_length is None:
            if self.command in ("POST", "PUT", "PATCH"):
                raise RequestBodyError(411, "Content-Length required")
            return None
        try:
            length = int(content_length.strip())
        except (TypeError, ValueError) as exc:
            raise RequestBodyError(400, "invalid Content-Length") from exc
        if length < 0:
            raise RequestBodyError(400, "invalid Content-Length")
        if length == 0:
            return b""
        try:
            data = self.rfile.read(length)
        except OSError as exc:
            raise RequestBodyError(400, "failed to read request body") from exc
        if len(data) != length:
            raise RequestBodyError(400, "incomplete request body")
        return data

    def _upstream_headers(self, body) -> dict:
        connection_tokens = set()
        connection_value = self.headers.get("Connection", "")
        for token in connection_value.split(","):
            token = token.strip().lower()
            if token:
                connection_tokens.add(token)
        headers = {}
        for key, value in self.headers.items():
            low = key.lower()
            if (
                low in HOP_BY_HOP
                or low in connection_tokens
                or low in ("host", "content-length", "accept-encoding", "expect")
            ):
                continue
            headers[key] = value
        headers["Accept-Encoding"] = "identity"
        if body is not None:
            headers["Content-Length"] = str(len(body))
        return headers

    def _send_error_json(self, status: int, message: str) -> None:
        payload = json.dumps({"error": {"message": message, "type": "proxy_error"}}).encode("utf-8")
        try:
            self.send_response_only(status, None)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_stream_headers(self, status: int, reason: str, upstream_headers) -> None:
        self.send_response_only(status, reason or None)
        for key, value in upstream_headers:
            low = key.lower()
            if low in HOP_BY_HOP or low in ("content-length", "cache-control"):
                continue
            self.send_header(key, value)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()

    def _send_response_bytes(self, status: int, reason: str, upstream_headers, body: bytes, head_only: bool) -> bool:
        upstream_length = None
        self.send_response_only(status, reason or None)
        for key, value in upstream_headers:
            low = key.lower()
            if low == "content-length":
                upstream_length = value
                continue
            if low in HOP_BY_HOP:
                continue
            self.send_header(key, value)
        if head_only:
            self.send_header("Content-Length", upstream_length if upstream_length is not None else str(len(body)))
        else:
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if not head_only and body:
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False
        return True

    def _write_record(self, record: dict) -> None:
        with self.server.lock:
            try:
                append_jsonl(self.server.log_path, record)
            except OSError as exc:
                print(f"kv-trace-proxy: failed to write log: {exc}", file=sys.stderr)

    def _commit_session(self, session_id: str, pending_state, status: int) -> None:
        if pending_state is None or not (200 <= status < 300):
            return
        with self.server.lock:
            self.server.sessions[session_id] = pending_state

    def _build_record(
        self,
        session_id: str,
        endpoint: str,
        model: str,
        stream_flag: bool,
        total_tokens: int,
        decision: dict,
        metrics: MetricExtractor,
        upstream_status: int,
        started: float,
    ) -> dict:
        return {
            "ts": time.time(),
            "session_id": session_id,
            "endpoint": endpoint,
            "model": model,
            "stream": bool(stream_flag),
            "total_tokens": int(total_tokens),
            "live_tokens_before": int(decision.get("live_tokens_before", 0)),
            "live_prompt_common": int(decision.get("live_prompt_common", 0)),
            "prefix_hit_ratio": round(float(decision.get("prefix_hit_ratio", 0.0)), 4),
            "memory_miss_reason": decision.get("memory_miss_reason", "passthrough"),
            "cached_tokens": metrics.cached_tokens,
            "prompt_ms": metrics.prompt_ms,
            "predicted_per_second": metrics.predicted_per_second,
            "upstream_status": int(upstream_status),
            "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
        }

    def _handle_request(self) -> None:
        started = time.monotonic()
        endpoint = urlsplit(self.path).path or self.path
        method = self.command
        session_id = self._session_id()
        metrics = MetricExtractor()

        try:
            body = self._read_request_body()
        except RequestBodyError as exc:
            decision = {
                "memory_miss_reason": "passthrough",
                "live_tokens_before": 0,
                "live_prompt_common": 0,
                "prefix_hit_ratio": 0.0,
            }
            record = self._build_record(session_id, endpoint, "", False, 0, decision, metrics, exc.status, started)
            self._write_record(record)
            self._send_error_json(exc.status, str(exc))
            return

        accept_sse = "text/event-stream" in (self.headers.get("Accept", "").lower())
        suffix = getattr(self.server, "suffix", None)
        chat_payload = None
        parsed_body = None
        if body:
            try:
                parsed_body = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                parsed_body = None

        forward_body = body
        model = ""
        stream_flag = accept_sse
        total_tokens = 0
        decision = {
            "memory_miss_reason": "passthrough",
            "live_tokens_before": 0,
            "live_prompt_common": 0,
            "prefix_hit_ratio": 0.0,
        }
        pending_session_state = None

        if endpoint in CHAT_ENDPOINTS and isinstance(parsed_body, dict):
            chat_payload = parsed_body
            if suffix:
                current_model = chat_payload.get("model")
                if isinstance(current_model, str) and not current_model.endswith(suffix):
                    chat_payload["model"] = current_model + suffix
                    forward_body = json.dumps(
                        chat_payload, ensure_ascii=False, separators=(",", ":")
                    ).encode("utf-8")
            cur = normalize_request(chat_payload)
            model = cur["model"]
            total_tokens = cur["total_tokens"]
            stream_flag = bool(cur and (accept_sse or chat_payload.get("stream") is True))
            with self.server.lock:
                prev = self.server.sessions.get(session_id)
                decision = classify_cache_decision(prev, cur)
            pending_session_state = {
                "model": cur["model"],
                "system_hash": cur["system_hash"],
                "system_tokens": cur["system_tokens"],
                "tools_hash": cur["tools_hash"],
                "tools_tokens": cur["tools_tokens"],
                "msg_hashes": list(cur["msg_hashes"]),
                "msg_tokens": list(cur["msg_tokens"]),
                "total_tokens": cur["total_tokens"],
            }
        else:
            if isinstance(parsed_body, dict):
                if isinstance(parsed_body.get("model"), str):
                    model = parsed_body["model"]
                if parsed_body.get("stream") is True:
                    stream_flag = True

        plan = self.server.upstream
        connection_cls = http.client.HTTPSConnection if plan["scheme"] == "https" else http.client.HTTPConnection
        conn = None
        resp = None
        try:
            conn = connection_cls(plan["hostname"], plan["port"], timeout=300)
            target = plan["base_path"] + self.path
            conn.request(method, target, body=forward_body, headers=self._upstream_headers(forward_body))
            resp = conn.getresponse()
            status = resp.status
            reason = resp.reason
            upstream_headers = resp.getheaders()
            content_type = (resp.getheader("Content-Type") or "").lower()
            streaming = stream_flag or "text/event-stream" in content_type

            if streaming:
                client_gone = False
                upstream_error = False
                try:
                    self._send_stream_headers(status, reason, upstream_headers)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    client_gone = True
                if not client_gone:
                    while True:
                        try:
                            chunk = resp.read1(8192)
                        except (OSError, http.client.HTTPException):
                            upstream_error = True
                            break
                        if not chunk:
                            break
                        metrics.feed(chunk)
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            client_gone = True
                            break
                metrics.finish()
                if not client_gone and not upstream_error:
                    self._commit_session(session_id, pending_session_state, status)
                record = self._build_record(
                    session_id, endpoint, model, stream_flag, total_tokens, decision, metrics, status, started
                )
                self._write_record(record)
                return

            try:
                response_body = resp.read()
            except (OSError, http.client.HTTPException) as exc:
                record = self._build_record(
                    session_id, endpoint, model, stream_flag, total_tokens, decision, metrics, 502, started
                )
                self._write_record(record)
                self._send_error_json(502, f"upstream read failed: {exc}")
                return
            metrics.consume_json_bytes(response_body)
            record = self._build_record(
                session_id, endpoint, model, stream_flag, total_tokens, decision, metrics, status, started
            )
            self._write_record(record)
            if self._send_response_bytes(status, reason, upstream_headers, response_body, method == "HEAD"):
                self._commit_session(session_id, pending_session_state, status)
        except (OSError, http.client.HTTPException) as exc:
            record = self._build_record(
                session_id, endpoint, model, stream_flag, total_tokens, decision, metrics, 502, started
            )
            self._write_record(record)
            self._send_error_json(502, f"upstream request failed: {exc}")
        finally:
            if resp is not None:
                try:
                    resp.close()
                except OSError:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KV prefix-cache trace proxy")
    parser.add_argument("--listen", default="127.0.0.1:8009", help="HOST:PORT to listen on")
    parser.add_argument("--upstream", default="http://127.0.0.1:8000", help="upstream base URL")
    parser.add_argument("--log", default="/tmp/kv-trace.jsonl", help="JSONL trace output path")
    parser.add_argument("--append-concise-suffix", default=None, help="suffix appended to chat model names")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        host, port = parse_listen(args.listen)
        upstream = parse_upstream(args.upstream)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        server = KVTraceServer((host, port), upstream, args.log, args.append_concise_suffix)
    except OSError as exc:
        print(f"kv-trace-proxy: cannot bind {host}:{port}: {exc}", file=sys.stderr)
        return 1

    def stop_server(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop_server)
    signal.signal(signal.SIGTERM, stop_server)
    actual_host, actual_port = server.server_address[0], server.server_address[1]
    print(
        f"kv-trace-proxy listening on {actual_host}:{actual_port} -> {args.upstream} log={args.log}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
