#!/usr/bin/env python3
"""Batch TTS with Reverb: every .md/.txt -> normalised MP3, same name, same folder.

    tts/tts_batch.py a.md                      # en, preset voice en_female_narrator
    tts/tts_batch.py -l fr ~/Texts/            # preset voice fr_female_standard
    tts/tts_batch.py --preset en_male_narrator_2 ~/Texts/
    tts/tts_batch.py --voice my_voice.wav -l fr --ref-text /tmp/my_voice_fr.txt

Generation goes through the warm local audiocpp_server (C++ GGML Q8_0, CUDA) when the
voice is known to it (built-in presets or a voice registered in its server.json);
any other --voice reference falls back to the Python torch engine.
REVERB_ENGINE=python forces the fallback. ffmpeg mastering (2-pass loudnorm + MP3)
runs in a small thread pool so it hides behind the next file's synthesis.
"""
import argparse
import atexit
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVERB_HOME = Path(os.environ.get(
    "REVERB_HOME", os.path.expanduser("~/apps/TTS/newModels/tts")))
REVERB_PY = Path(os.environ.get("REVERB_PY", REVERB_HOME / ".venv-reverb/bin/python"))
LANGS = {"en", "fr", "de", "es", "it", "pl", "pt"}
SR = 24000
TEXT_EXT = {".md", ".txt"}
TTY = sys.stderr.isatty()
ENGINE = os.environ.get("REVERB_ENGINE", "auto").lower()  # auto | server | python | sm61

SERVER_URL = os.environ.get("REVERB_SERVER_URL", "http://127.0.0.1:8095")
SERVER_BIN = Path(os.environ.get(
    "REVERB_SERVER_BIN", REVERB_HOME / "audio.cpp/build-cuda-sm61/bin/audiocpp_server"))
SERVER_CONFIG = Path(os.environ.get(
    "REVERB_SERVER_CONFIG", REVERB_HOME / "gguf_reverb/server.json"))
# Map a reference WAV stem to a server.json voice_preset id. Empty by default:
# add entries here (or pass --preset) if you registered custom voices.
SERVER_VOICE_BY_STEM: dict[str, str] = {}


def clean(md: str) -> str:
    """Drop markdown furniture the model would otherwise read aloud."""
    md = re.sub(r"```.*?```", " ", md, flags=re.S)  # code blocks
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)  # images
    md = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", md)  # links -> label
    md = re.sub(r"<[^>]+>", " ", md)  # html
    md = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", md)  # headings
    md = re.sub(r"(?m)^\s{0,3}>\s?", "", md)  # blockquotes
    md = re.sub(r"(?m)^\s*[-*+]\s+", "", md)  # bullets
    md = re.sub(r"[*_`~]+", "", md)  # emphasis
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def master(wav: Path, mp3: Path) -> None:
    """Compress for density, two-pass loudnorm to YouTube level, then MP3."""
    def chain(extra: str = "") -> str:
        return ("acompressor=threshold=-20dB:ratio=3:attack=5:release=200,"
                "loudnorm=I=-14:TP=-1.5:LRA=11" + extra)

    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav),
         "-af", chain(":print_format=json"), "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    m = dict(re.findall(r'"(input_[a-z]+|target_offset)"\s*:\s*"([-0-9.]+)"', p.stderr))
    second = chain(
        f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
        f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
        f":offset={m['target_offset']}:linear=true,aresample=48000"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav),
         "-af", second, "-c:a", "libmp3lame", "-b:a", "192k", str(mp3)],
        check=True,
    )


def collect(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in TEXT_EXT)
        elif p.suffix.lower() in TEXT_EXT:
            out.append(p)
    return out


def resolve(path: Path) -> Path:
    """Accept a path relative to the cwd or to this script's folder."""
    return path if path.exists() else HERE / path


def server_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def ensure_server() -> None:
    """Start audiocpp_server if unhealthy; stop it on exit only when we started it."""
    if server_healthy():
        return
    if not SERVER_BIN.is_file():
        sys.exit(f"audiocpp_server not found: {SERVER_BIN}")
    cuda_home = Path(os.environ.get("CUDA_HOME", os.path.expanduser("~/cuda-12.8")))
    env = dict(os.environ, LD_LIBRARY_PATH=f"{cuda_home / 'lib64'}{os.environ.get('LD_LIBRARY_PATH', '') and ':' + os.environ['LD_LIBRARY_PATH']}")
    log = SERVER_CONFIG.parent / "out" / "server_autostart.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([str(SERVER_BIN), "--config", str(SERVER_CONFIG), "--log"],
                            env=env, stdout=log.open("ab"), stderr=subprocess.STDOUT,
                            start_new_session=True)
    for _ in range(90):
        if server_healthy():
            atexit.register(lambda: (proc.poll() is None and proc.terminate()))
            return
        if proc.poll() is not None:
            break
        time.sleep(1)
    tail = log.read_text(errors="ignore")[-400:] if log.exists() else ""
    sys.exit(f"audiocpp_server did not become healthy:\n{tail}")


class ServerEngine:
    def __init__(self, iso: str, voice_id: str):
        ensure_server()
        self.iso = iso
        self.voice_id = voice_id
        self._verbalizer = None

    def _spoken(self, text: str) -> str:
        # The Python package normalizes numbers/dates internally; the C++ server
        # does not, so verbalis runs here. Never on the python engine path.
        if self._verbalizer is None:
            try:
                import verbalis
                self._verbalizer = verbalis.Verbalizer(self.iso)
            except Exception as e:
                print(f"verbalis unavailable ({e}), sending raw text", file=sys.stderr)
                self._verbalizer = False
        if self._verbalizer:
            try:
                return self._verbalizer.process(text)
            except Exception:
                return text
        return text

    def generate(self, text: str):
        import soundfile as sf
        import numpy as np
        payload = {"model": "reverb", "input": self._spoken(text),
                   "voice": self.voice_id, "language": self.iso}
        # blind ear gate 2026-12-09: steps=6 acceptable 9/10, passes the >=90% bar
        payload["num_inference_steps"] = int(os.environ.get("REVERB_STEPS", "6"))
        req = urllib.request.Request(
            f"{SERVER_URL}/v1/audio/speech", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload).encode("utf-8"))
        with urllib.request.urlopen(req, timeout=900) as r:
            pcm, sr = sf.read(io.BytesIO(r.read()), dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        assert sr == SR, f"unexpected sample rate {sr}"
        return np.asarray(pcm, dtype=np.float32).reshape(-1)


def resolve_preset_name(tts, iso: str) -> str:
    """The model's own preset for a language: female variant first, then any."""
    names = tts.preset_voices()
    if not names:
        sys.exit(f"no preset voices available for language '{iso}'")
    for want in (f"{iso}_female_standard", f"{iso}_female_narrator"):
        if want in names:
            return want
    prefixed = sorted(n for n in names if n.startswith(f"{iso}_"))
    return prefixed[0] if prefixed else names[0]


def load_python_engine(iso: str, voice: Path | None, preset: str | None, ref_text: Path | None):
    """Returns (voice_label, generate): generate(text) -> 1-D float32 pcm at SR."""
    import numpy as np
    import torch

    sys.path.insert(0, str(REVERB_HOME / "tts-vl"))
    from app.int8 import load_int8

    tts, _ = load_int8("cuda", torch.float32)
    if voice is not None:
        text_file = ref_text if ref_text else voice.with_suffix(".txt")
        if not text_file.is_file():
            sys.exit(f"reference transcript not found: {text_file} "
                     f"(must be the exact words spoken in {voice.name}; pass --ref-text)")
        state = tts.voice(str(voice), text_file.read_text(encoding="utf-8").strip(),
                          language=iso)
        label = f"python voice={voice.name}"
    else:
        name = preset or resolve_preset_name(tts, iso)
        state = tts.preset_voice(name)
        label = f"python preset={name}"

    def generate(text: str):
        audio = tts.generate(text, state, language=iso)
        pcm = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        return np.asarray(pcm).reshape(-1).astype("float32")

    return label, generate


def _load_split_text():
    """reverb_tts.text.split_text loaded by file path (avoids the heavy reverb_tts/__init__ import)."""
    import importlib.util
    for p in sys.path:
        f = Path(p) / "reverb_tts" / "text.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("reverb_text_fast", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.split_text
    raise RuntimeError("reverb_tts/text.py not found on sys.path")


class SM61Adapter:
    """W8A8 sm61 engine: split_text pieces (upstream LONGEST/PIECE) at B=2, plain-concat join."""

    def __init__(self, iso: str, voice: Path | None, preset: str | None, ref_text: Path | None):
        sys.path.insert(0, str(REVERB_HOME / "reverb_sm61"))
        from reverb_sm61_engine import ReverbSM61Engine
        self.iso = iso
        self.steps = int(os.environ.get("REVERB_STEPS", "6"))

        def build(fast):
            eng = ReverbSM61Engine(max_B=4, max_seq=1280, max_F=1024, fast=fast)
            try:
                if voice is not None:
                    tf = ref_text if ref_text else voice.with_suffix(".txt")
                    if not tf.is_file():
                        sys.exit(f"reference transcript not found: {tf} (pass --ref-text)")
                    return eng, eng.load_clone_voice(voice, tf.read_text(encoding="utf-8").strip(), iso)
                return eng, eng.load_preset_voice(preset or resolve_builtin_preset(iso))
            except RuntimeError:
                eng.close()
                raise

        try:
            self.eng, self.state = build(True)
        except RuntimeError:
            self.eng, self.state = build(False)  # uncached voice encode: slow engine
        atexit.register(self.eng.close)
        self._split_text = _load_split_text()

    def generate(self, text: str):
        import numpy as np
        pieces = self._split_text(text, self.state.transcript, self.state.speech_frames,
                                   int(30.0 * 25), int(15.0 * 25))
        pcms = self.eng.generate_many(pieces, self.state, self.iso, steps=self.steps, batch_size=4)
        return np.concatenate(pcms).astype(np.float32) if pcms else np.zeros(0, dtype=np.float32)


def load_engine(iso: str, voice: Path | None, preset: str | None, ref_text: Path | None):
    """Server voice when known, python torch engine otherwise."""
    if ENGINE == "sm61":
        adapter = SM61Adapter(iso, voice, preset, ref_text)

        def gen(text, _a=adapter):
            return _a.generate(text)
        gen.close = adapter.eng.close
        return f"sm61 {'voice=' + voice.name if voice else 'preset'}", gen
    if ENGINE != "python":
        if voice is not None:
            server_voice = SERVER_VOICE_BY_STEM.get(voice.stem)
            if server_voice:
                engine = ServerEngine(iso, server_voice)
                return f"server voice={server_voice}", engine.generate
        elif preset:
            engine = ServerEngine(iso, preset)
            return f"server preset={preset}", engine.generate
        else:
            # the server knows the package's built-in voices by name
            engine = ServerEngine(iso, resolve_builtin_preset(iso))
            return f"server preset={engine.voice_id}", engine.generate
    label, generate = load_python_engine(iso, voice, preset, ref_text)
    return label, generate


# the package's built-in voices.json names (from the server's own error listing)
BUILTIN_VOICES = (
    "de_female_standard", "de_male_standard", "en_female_narrator", "en_female_whisper",
    "en_male_angry", "en_male_narrator_1", "en_male_narrator_2", "es_male_standard_1",
    "es_male_standard_2", "fr_female_standard", "fr_male_standard", "it_male_expressive",
    "it_male_standard", "pl_male_standard", "pt_female_standard", "pt_male_standard",
)


def resolve_builtin_preset(iso: str) -> str:
    """Same preference as the python path's resolve_preset_name, without loading torch."""
    for want in (f"{iso}_female_standard", f"{iso}_female_narrator"):
        if want in BUILTIN_VOICES:
            return want
    prefixed = sorted(v for v in BUILTIN_VOICES if v.startswith(f"{iso}_"))
    return prefixed[0] if prefixed else "en_female_narrator"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="text files and/or folders")
    ap.add_argument("-v", "--voice", default=None,
                    help="clone from this reference clip (needs a transcript: --ref-text or <voice>.txt)")
    ap.add_argument("--preset", default=None,
                    help="use a model preset voice, e.g. en_male_narrator_2")
    ap.add_argument("-l", "--lang", default="en",
                    help="en, fr, de, es, it, pl, pt (default: en)")
    ap.add_argument("--ref-text", default=None,
                    help="transcript of --voice (default: the voice's .txt)")
    ap.add_argument("-o", "--out", default=None,
                    help="output folder (default: beside each input file)")
    ap.add_argument("--workers", type=int, default=2,
                    help="ffmpeg mastering threads (default: 2)")
    a = ap.parse_args()

    # the python fallback lives in its own venv, so switch interpreter before torch
    if REVERB_PY.is_file() and Path(sys.executable).resolve() != REVERB_PY.resolve():
        os.execv(str(REVERB_PY), [str(REVERB_PY), __file__, *sys.argv[1:]])

    iso = a.lang.lower()
    if iso not in LANGS:
        sys.exit(f"unknown language {a.lang!r}; reverb supports: {', '.join(sorted(LANGS))}")

    voice = resolve(Path(a.voice)) if a.voice else None
    if voice is not None and not voice.is_file():
        sys.exit(f"voice reference not found: {voice}")
    if voice is None and a.ref_text:
        sys.exit("--ref-text requires --voice")

    files = collect(a.paths)
    if not files:
        sys.exit("no .md/.txt files found")

    out_dir = Path(a.out) if a.out else None
    todo = [f for f in files
            if not ((out_dir or f.parent) / (f.stem + ".mp3")).exists()]
    print(f"{len(files)} file(s), {len(files) - len(todo)} already done | lang={iso}")
    if not todo:
        return 0

    # auto default: sm61 wins multi-file batches and multi-segment long texts
    # (Neville-EN.md: 9.5 s cold B=4 vs 19.4 s server); server wins short 1-shot takes.
    global ENGINE
    if ENGINE == "auto":
        if len(todo) >= 2:
            ENGINE = "sm61"
        elif len(todo) == 1 and len(clean(todo[0].read_text(encoding="utf-8"))) >= 600:
            ENGINE = "sm61"
    t0 = time.perf_counter()
    label, generate = load_engine(iso, voice, a.preset,
                                   Path(a.ref_text) if a.ref_text else None)
    close_engine = getattr(generate, "close", None)  # sm61 engine (also atexit-registered)
    print(f"engine ready in {time.perf_counter() - t0:.1f}s | {label}")

    failed = []
    mastered = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {}
        for f in todo:
            out = out_dir or f.parent
            out.mkdir(parents=True, exist_ok=True)
            dst = out / (f.stem + ".mp3")
            wav = out / (f.stem + ".wav")
            text = clean(f.read_text(encoding="utf-8"))
            if not text:
                print(f"skip {f.name}: no text")
                continue
            try:
                t = time.perf_counter()
                pcm = generate(text)
                if pcm.size == 0:
                    raise RuntimeError("empty audio")
                import soundfile as sf
                sf.write(wav, pcm, SR, subtype="PCM_16")
                seconds = len(pcm) / SR
                gen_t = time.perf_counter() - t
                print(f"  {dst.name}  {seconds:6.1f}s audio  "
                      f"{seconds / max(gen_t, 0.01):.2f}x realtime  (mastering...)")
                # loudnorm + mp3 off the synth path; the wav goes when the future is done
                futures[pool.submit(master, wav, dst)] = (f, dst, seconds)
            except Exception as e:  # keep the batch going
                failed.append(f.name)
                print(f"  {f.name}: FAILED ({type(e).__name__}: {e})")
        for fut in as_completed(futures):
            f, dst, seconds = futures[fut]
            try:
                fut.result()
                wav = dst.with_suffix(".wav")
                wav.unlink(missing_ok=True)
                mastered.append((f, dst, seconds))
            except Exception as e:
                failed.append(f.name)
                wav = dst.with_suffix(".wav")
                wav.unlink(missing_ok=True)
                print(f"  {f.name}: MASTER FAILED ({type(e).__name__}: {e})")
    for f, dst, seconds in mastered:
        print(f"  -> {dst}")

    if close_engine is not None:
        close_engine()
    if failed:
        print(f"\n{len(failed)} failed: {', '.join(failed)}")
        return 1
    print("\ndone")
    return 0


if __name__ == "__main__":
    sys.exit(main())
