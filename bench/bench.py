#!/usr/bin/env python3
"""Minimal llama.cpp / koboldcpp benchmark harness: one server at a time, VRAM checked between runs."""
import json, os, re, shlex, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path

HOME = Path.home()
PRISM = os.environ.get("PRISM_DIR", str(HOME / "apps/prism-llamacpp"))
KOBOLD = os.environ.get("KOBOLD_BIN", str(HOME / "apps/koboldcpp/koboldcpp-linux-x64"))
KINDI = os.environ.get("KINDI_DIR", str(HOME / "apps/kindi"))
KINDI_LAUNCH = f"{KINDI}/run_kindi.sh"
KINDI_MODEL = "bonsai"
KINDI_CTX = 65536
MODELS = os.environ.get("MODELS_DIR", str(HOME / "apps/koboldcpp/models"))
PORT = 8090
LOG = os.environ.get("BENCH_LOG", str(Path(__file__).with_name("last.log")))
RESULTS = os.environ.get("BENCH_RESULTS", str(Path(__file__).with_name("results.jsonl")))

NV = f"{HOME}/.local/lib/python3.13/site-packages/nvidia"
ENV = dict(os.environ)
ENV["LD_LIBRARY_PATH"] = f"{NV}/cuda_runtime/lib:{NV}/cublas/lib:{PRISM}/bin"

PROMPT = (
    "1) Écris une fonction Python `chunk(l, n)` qui découpe une liste en sous-listes de taille n, "
    "avec gestion des cas limites.\n"
    "2) En 3 phrases : pourquoi un LLM quantifié en 4 bits perd-il surtout du raisonnement long "
    "et peu du style ?"
)

EDIT_PROMPT = (
    "Voici un fichier Python avec un bug :\n"
    "```python\ndef chunk(l, n):\n    out = []\n    for i in range(0, len(l), n):\n"
    "        out.append(l[i:i + n])\n    return out\n\n"
    "def mean(xs):\n    return sum(xs) / len(xs)\n```\n"
    "Corrige `mean([])` pour renvoyer `None` au lieu de lever une exception, "
    "puis corrige `chunk([])` pour renvoyer `[]` et pas `[[]]`. "
    "Réécris le fichier complet corrigé, sans commentaire."
)


def sh(cmd):
    return subprocess.run(shlex.split(cmd), capture_output=True, text=True).stdout.strip()


def vram():
    out = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
    return int(out.splitlines()[0]) if out else -1


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.alive = 0, True

    def run(self):
        while self.alive:
            self.peak = max(self.peak, vram())
            time.sleep(0.15)


def build_cmd(engine, model, args):
    if engine == "kindi":
        return [KINDI_LAUNCH, "bonsai", "serve", "--ctx", str(KINDI_CTX),
                "--port", str(PORT)] + args
    if engine == "kobold":
        return [KOBOLD, "--model", f"{MODELS}/{model}", "--host", "127.0.0.1",
                "--port", str(PORT), "--skiplauncher", "-t", "4"] + args
    return [f"{PRISM}/bin/llama-server", "-m", f"{MODELS}/{model}", "--host", "127.0.0.1",
            "--port", str(PORT), "--no-warmup", "-t", "4", "-np", "1", "-fit", "off"] + args


def wait_ready(timeout, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2) as r:
                    if r.status == 200:
                        return time.time() - t0
            except Exception:
                pass
        time.sleep(1)
    return None


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def kill_all(proc=None, baseline=None):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    sh("pkill -INT -f 'llama-server -m'")
    sh("pkill -INT -f koboldcpp-linux-x64")
    limit = (baseline if baseline is not None else 0) + 100
    for _ in range(60):
        if vram() <= limit:
            return vram()
        time.sleep(1)
    return vram()


def log_timings():
    """koboldcpp logs one CtxLimit line per request with exact prefill/decode rates."""
    try:
        txt = open(LOG, errors="replace").read()
    except Exception:
        return {}
    hits = re.findall(r"Processed:(\d+) in ([\d.]+)s \(([\d.]+)T/s\), Generated:(\d+)/\d+ in ([\d.]+)s \(([\d.]+)T/s\)", txt)
    if not hits:
        return {}
    p_n, p_s, p_t, g_n, g_s, g_t = hits[-1]
    return {"prefill_n": int(p_n), "prefill_s": float(p_s), "prefill_tps": float(p_t),
            "gen_n": int(g_n), "gen_s": float(g_s), "decode_tps": float(g_t)}


def run(name, model, args, engine="prism", prompt=PROMPT, max_tokens=256, load_timeout=180,
        long_probe=False):
    cmd = build_cmd(engine, model, args)
    rec = {"name": name, "model": model, "engine": engine, "args": " ".join(args),
           "vram_idle_before": vram()}
    env = dict(os.environ) if engine == "kindi" else ENV
    if engine == "kindi":
        env["KINDI_PROMPT_CACHE"] = "0"       # cold prefill, even for the second prompt
    with open(LOG, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
        try:
            dt = wait_ready(load_timeout, p)
            if dt is None:
                rec["error"] = ("server exited" if p.poll() is not None
                                else f"load timeout >{load_timeout}s")
            else:
                rec["load_s"] = round(dt, 1)
                rec["vram_loaded"] = vram()
                s = Sampler(); s.start()
                t0 = time.time()
                try:
                    payload = {
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
                        "stream": False}
                    if engine == "kindi":
                        payload["model"] = KINDI_MODEL
                    r = post("/v1/chat/completions", payload)
                    wall = time.time() - t0
                    s.alive = False; s.join()
                    tm = r.get("timings") or {}
                    u = r.get("usage") or {}
                    msg = r["choices"][0]["message"]
                    txt = (msg.get("content") or "")
                    if not txt.strip():
                        txt = (msg.get("reasoning_content") or msg.get("reasoning") or "")
                    rec.update({
                        "wall_s": round(wall, 1),
                        "prompt_tokens": tm.get("prompt_n", u.get("prompt_tokens")),
                        "gen_tokens": tm.get("predicted_n", u.get("completion_tokens")),
                        "prefill_tps": round(tm.get("prompt_per_second", 0), 1),
                        "decode_tps": round(tm.get("predicted_per_second", 0), 1),
                        "vram_peak": s.peak, "text": txt[:1500],
                    })
                    if engine == "kindi":
                        kt = r.get("timing") or {}
                        rec["prompt_tokens"] = u.get("prompt_tokens")
                        rec["gen_tokens"] = u.get("completion_tokens")
                        if kt.get("prompt_s"):
                            rec["prefill_tps"] = round(
                                kt.get("prompt_new_tokens", 0) / kt["prompt_s"], 1)
                        rec["decode_tps"] = round(kt.get("gen_tok_s", 0), 1)
                        rec["timing_method"] = "kindi-timing"
                    if engine == "kobold":
                        kt = log_timings()
                        rec["kobold_timings"] = kt
                        if kt.get("decode_tps"):
                            rec["prefill_tps"] = kt["prefill_tps"]
                            rec["decode_tps"] = kt["decode_tps"]
                            rec["prompt_tokens"] = kt["prefill_n"]
                            rec["gen_tokens"] = kt["gen_n"]
                            rec["timing_method"] = "kobold-log"
                    if engine == "kobold" and rec.get("timing_method") != "kobold-log":
                        # fallback if kobold CtxLimit line is absent: derive timings from a 4-token probe
                        t1 = time.time()
                        post("/v1/chat/completions", {
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 4, "temperature": 0.6, "stream": False})
                        probe = time.time() - t1
                        gen = rec.get("gen_tokens") or 0
                        if gen > 4 and wall > probe:
                            rec["prefill_tps"] = round(
                                (rec.get("prompt_tokens") or 0) / probe, 1)
                            rec["decode_tps"] = round((gen - 4) / (wall - probe), 1)
                            rec["timing_method"] = "probe-delta"
                    if long_probe:
                        r2 = post("/v1/chat/completions", {
                            "messages": [{"role": "user", "content": (PROMPT + "\n") * 11}],
                            "max_tokens": 16, "temperature": 0.6, "stream": False})
                        t2 = r2.get("timing") or r2.get("timings") or {}
                        if engine == "kindi" and t2.get("prompt_s"):
                            rec["prefill_tps_1k"] = round(
                                t2.get("prompt_new_tokens", 0) / t2["prompt_s"], 1)
                            rec["prefill_tokens_1k"] = (r2.get("usage") or {}).get("prompt_tokens")
                        elif t2:
                            rec["prefill_tps_1k"] = round(t2.get("prompt_per_second", 0), 1)
                            rec["prefill_tokens_1k"] = t2.get("prompt_n")
                        elif engine == "kobold":
                            kt2 = log_timings()
                            if kt2.get("prefill_tps"):
                                rec["prefill_tps_1k"] = kt2["prefill_tps"]
                                rec["prefill_tokens_1k"] = kt2["prefill_n"]
                except Exception as e:
                    s.alive = False
                    rec["error"] = f"request: {e}"
        finally:
            rec["vram_after_kill"] = kill_all(p, rec["vram_idle_before"])
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    pp1k = (f" pp1k={rec['prefill_tps_1k']}"
            + (f"({rec['prefill_tokens_1k']}t)" if rec.get("prefill_tokens_1k") else "")
            if "prefill_tps_1k" in rec else "")
    print(f"{rec['name']:<26} load={rec.get('load_s')}s vram={rec.get('vram_loaded')}/"
          f"{rec.get('vram_peak')}MiB pp={rec.get('prefill_tps')}{pp1k} tg={rec.get('decode_tps')} "
          f"{'ERR: ' + rec['error'] if 'error' in rec else ''} after={rec['vram_after_kill']}",
          flush=True)
    return rec


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    if spec.pop("reset", False):
        open(RESULTS, "w").close()
    run(**spec)
