#!/usr/bin/env python3
"""Vision smoke test: start server with mmproj, send one image, record timings."""
import base64, json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench

IMG = os.environ.get("VISION_IMG", str(Path.home() / "apps/TTI/output.png"))
Q = "Décris cette image en 2 phrases, puis dis quel type de rendu c'est."


def run_vision(name, model, mmproj, extra=None):
    args = ["-ngl", "99", "-fa", "on", "-c", "8192", "-ctk", "q8_0", "-ctv", "q4_0",
            "--mmproj", f"{bench.MODELS}/{mmproj}"] + (extra or [])
    cmd = bench.build_cmd("prism", model, args)
    rec = {"name": name, "model": model, "mmproj": mmproj, "args": " ".join(args)}
    with open(bench.LOG, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=bench.ENV)
        try:
            dt = bench.wait_ready(180)
            if dt is None:
                rec["error"] = "load timeout"
            else:
                rec["load_s"] = round(dt, 1)
                rec["vram_loaded"] = bench.vram()
                b64 = base64.b64encode(open(IMG, "rb").read()).decode()
                s = bench.Sampler(); s.start()
                try:
                    r = bench.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": [
                            {"type": "text", "text": Q},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{b64}"}}]}],
                        "max_tokens": 160, "temperature": 0.4, "stream": False})
                    s.alive = False; s.join()
                    tm = r.get("timings") or {}
                    msg = r["choices"][0]["message"]
                    txt = msg.get("content") or msg.get("reasoning_content") or ""
                    rec.update({"vram_peak": s.peak,
                                "prefill_tps": round(tm.get("prompt_per_second", 0), 1),
                                "decode_tps": round(tm.get("predicted_per_second", 0), 1),
                                "text": txt[:900]})
                except Exception as e:
                    s.alive = False
                    rec["error"] = f"request: {e}"
        finally:
            rec["vram_after_kill"] = bench.kill_all()
    with open(bench.RESULTS, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(name, "->", {k: v for k, v in rec.items() if k not in ("text", "args")}, flush=True)
    return rec


if __name__ == "__main__":
    run_vision(**json.loads(sys.argv[1]))
