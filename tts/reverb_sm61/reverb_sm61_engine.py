#!/usr/bin/env python3
"""Production W8A8 sm_61 Reverb-TTS engine (ctypes libreverb_sm61.so + Stream-1 cuDNN Higgs)."""
import ctypes
import hashlib
import os
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TTS_ROOT = HERE.parent
SR = 24000
FRAME_RATE = 25


class _Stats(ctypes.Structure):
    _fields_ = [
        ("prefix_ms", ctypes.c_float),
        ("passes_ms", ctypes.c_float),
        ("sampler_ms", ctypes.c_float),
        ("total_ms", ctypes.c_float),
        ("gemm_ms", ctypes.c_float),
        ("attn_ms", ctypes.c_float),
        ("glue_ms", ctypes.c_float),
        ("sampler_sync_ms", ctypes.c_float),
    ]


@dataclass
class VoiceState:
    codes: torch.Tensor       # [8, R] int64 on GPU
    frames: int
    speech_frames: int
    transcript: str
    language: str


def _char_weight(ch: str) -> float:
    cat = unicodedata.category(ch)
    if cat in ("Zs", "Zl", "Zp"):
        return 0.2
    if cat in ("Mn", "Mc", "Me"):
        return 0.0
    if cat.startswith(("P", "S")):
        return 0.5
    if cat.startswith("N"):
        return 3.5
    return 1.0


def prepare_text(text: str) -> str:
    text = re.sub(r"[()\[\]{}]", "", text)
    return " ".join(text.split())


def estimate_frames(text: str, ref_text: str, ref_frames: int) -> int:
    rw = sum(_char_weight(c) for c in ref_text)
    tw = sum(_char_weight(c) for c in text)
    f = tw / (rw / max(ref_frames, 1))
    if f < 50.0:
        f = 50.0 * ((f / 50.0) ** (1.0 / 3.0))
    return max(1, int(f))


def _levels_db(audio: np.ndarray, window: int) -> np.ndarray:
    n = len(audio) // window
    if n == 0:
        return np.empty(0, dtype=np.float32)
    frames = audio[: n * window].reshape(n, window)
    rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)).astype(np.float32)
    return 20.0 * np.log10(rms + 1e-10)


def cut_end_burst(audio: np.ndarray, sr: int = SR, span: float = 0.2) -> np.ndarray:
    """Port of audio.cpp frontend.cpp::cut_end_burst."""
    win = sr // 100
    lvl = _levels_db(audio, win)
    if lvl.size == 0:
        return audio
    peak = float(np.max(lvl))
    first = max(0, lvl.size - int(span * 100.0))
    quietest = first
    for w in range(first, lvl.size):
        if lvl[w] < lvl[quietest]:
            quietest = w
        elif (lvl[w] - lvl[quietest]) >= 15.0 and lvl[w] >= (peak - 30.0):
            return audio[: w * win]
    return audio


def trim_silence(audio: np.ndarray, sr: int = SR, keep: float = 0.1) -> np.ndarray:
    """Port of audio.cpp frontend.cpp::trim_silence."""
    win = sr // 100
    lvl = _levels_db(audio, win)
    loud = np.flatnonzero(lvl >= -50.0)
    if loud.size == 0:
        return audio
    sounds = [[int(loud[0]), int(loud[0])]]
    for idx in loud[1:]:
        idx = int(idx)
        if idx - sounds[-1][1] > 20:
            sounds.append([idx, idx])
        else:
            sounds[-1][1] = idx
    if len(sounds) > 1 and int(np.sum((loud >= sounds[0][0]) & (loud <= sounds[0][1]))) <= 12:
        sounds.pop(0)
    if len(sounds) > 1 and int(np.sum((loud >= sounds[-1][0]) & (loud <= sounds[-1][1]))) <= 12:
        sounds.pop()
    margin = int(round(keep * 100.0))
    beg = max(sounds[0][0] - margin, 0) * win
    end = min(sounds[-1][1] + 1 + margin, lvl.size) * win
    return audio[beg:end]


class _Int8EmbModule(torch.nn.Module):
    def __init__(self, codes, scale):
        super().__init__()
        self.register_buffer("codes", codes.contiguous())
        self.register_buffer("scale", scale.reshape(-1, 1).float().contiguous())

    def forward(self, ids):
        return self.codes[ids].float() * self.scale[ids].float()


class _FactEmbModule(torch.nn.Module):
    def __init__(self, codes, scale, project_w):
        super().__init__()
        self.table = _Int8EmbModule(codes, scale)
        self.project_weight = torch.nn.Parameter(project_w.float().contiguous(), requires_grad=False)

    def forward(self, ids):
        return torch.nn.functional.linear(self.table(ids), self.project_weight)


class _TokenizerShim:
    """tokenizers-lib encode with the Qwen2Tokenizer call shape the engine uses."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self._t = Tokenizer.from_file(str(path))

    def encode(self, text, add_special_tokens=False):
        return self._t.encode(text, add_special_tokens=add_special_tokens).ids


class _FastTTS:
    """tts stand-in for the fast path: codec/tokenizer/embeddings/presets, no reverb_tts."""

    def __init__(self, cache_dir, codec, tokenizer, embed_tokens, audio_embeddings):
        self.codec = codec
        self.tokenizer = tokenizer
        import types
        self.network = types.SimpleNamespace(
            llm=types.SimpleNamespace(embed_tokens=embed_tokens),
            audio_embeddings=audio_embeddings)
        self._voices_dir = Path(cache_dir) / "voices"

    def preset_voice(self, name):
        import json as _json
        import types
        data = _json.loads((self._voices_dir / f"{name}.json").read_text(encoding="utf-8"))
        codes = torch.tensor(data["codes"], dtype=torch.int64)
        return types.SimpleNamespace(codes=codes, text=data["transcript"], language=data["language"],
                                     speech_frames=data.get("speech_frames"))

    def voice(self, *args, **kwargs):
        raise RuntimeError("fast engine: uncached custom voice encode needs the slow engine "
                           "(construct ReverbSM61Engine without fast=True)")


FAST_CACHE = Path.home() / ".cache/reverb_sm61/v1"


class ReverbSM61Engine:
    """W8A8 CUDA sm_61 generator + Stream-1 cuDNN Higgs decoder."""

    def __init__(self, max_B: int = 4, max_seq: int = 768, max_F: int = 512, fast: bool = False):
        self.max_B = max_B
        self.max_seq = max_seq
        self.max_F = max_F
        self._verbalizers: dict[str, object] = {}
        self._keepalive: list[torch.Tensor] = []
        if fast and self._init_fast():
            return
        sys.path.insert(0, str(TTS_ROOT / "tts-vl"))
        from app.int8 import load_int8

        self.max_B = max_B
        self.max_seq = max_seq
        self.max_F = max_F
        self._verbalizers: dict[str, object] = {}

        # int8-in-VRAM model + split codec (GPU decoder only, CPU encoder for clones)
        self.tts, _ = load_int8("cuda", torch.float32)
        # heuristic mode, not benchmark: every sentence has a new F and autotuning
        # each unseen shape costs seconds (measured: 9.5 s vs 0.6 s on the C4 set)
        torch.backends.cudnn.benchmark = False

        # Load the shared library AFTER torch so it shares torch's CUDA runtime & cuBLAS
        self.lib = ctypes.CDLL(str(HERE / "libreverb_sm61.so"))
        self._bind_capi()

        self.gen_stream = torch.cuda.Stream()
        self.dec_stream = torch.cuda.Stream()
        self.ctx = self.lib.reverb_sm61_create(max_B, max_seq, max_F)
        self.lib.reverb_sm61_set_stream(self.ctx, ctypes.c_void_p(self.gen_stream.cuda_stream))

        net = self.tts.network
        cfg = net.llm.config
        rot = net.llm.rotary_emb
        inv = getattr(rot, "inv_freq", None)
        theta = float((inv[0] / inv[1]) ** 64) if inv is not None else 1.0e6
        self.lib.reverb_sm61_set_config(
            self.ctx, float(getattr(cfg, "rms_norm_eps", 1e-6)), theta)

        # Keep concatenated weight tensors alive on GPU for the engine's lifetime
        self._keepalive: list[torch.Tensor] = []
        a_emb = net.audio_embeddings
        a_emb_s = a_emb.scale.reshape(-1).contiguous()
        a_heads = net.audio_heads.weight.detach().float().contiguous()
        f_norm = net.llm.norm.weight.detach().float().contiguous()
        self._keepalive.extend([a_emb.codes, a_emb_s, a_heads, f_norm])
        self.lib.reverb_sm61_set_globals(
            self.ctx, a_emb.codes.data_ptr(), a_emb_s.data_ptr(),
            a_heads.data_ptr(), f_norm.data_ptr(),
        )

        for i, layer in enumerate(net.llm.layers):
            sa, mlp = layer.self_attn, layer.mlp
            for proj in (sa.q_proj, sa.k_proj, sa.v_proj, sa.o_proj,
                         mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                assert getattr(proj, "bias", None) is None, f"Unexpected bias in layer {i}"
            w_qkv = torch.cat([sa.q_proj.codes, sa.k_proj.codes, sa.v_proj.codes], dim=0).contiguous()
            s_qkv = torch.cat([sa.q_proj.scale, sa.k_proj.scale, sa.v_proj.scale], dim=0).reshape(-1).contiguous()
            w_gu = torch.cat([mlp.gate_proj.codes, mlp.up_proj.codes], dim=0).contiguous()
            s_gu = torch.cat([mlp.gate_proj.scale, mlp.up_proj.scale], dim=0).reshape(-1).contiguous()
            s_o = sa.o_proj.scale.reshape(-1).contiguous()
            s_dn = mlp.down_proj.scale.reshape(-1).contiguous()
            in_n = layer.input_layernorm.weight.detach().float().contiguous()
            po_n = layer.post_attention_layernorm.weight.detach().float().contiguous()
            q_n = sa.q_norm.weight.detach().float().contiguous()
            k_n = sa.k_norm.weight.detach().float().contiguous()
            self._keepalive.extend([w_qkv, s_qkv, w_gu, s_gu, s_o, s_dn, in_n, po_n, q_n, k_n])
            self.lib.reverb_sm61_set_layer(
                self.ctx, i,
                in_n.data_ptr(), po_n.data_ptr(), q_n.data_ptr(), k_n.data_ptr(),
                w_qkv.data_ptr(), s_qkv.data_ptr(),
                sa.o_proj.codes.data_ptr(), s_o.data_ptr(),
                w_gu.data_ptr(), s_gu.data_ptr(),
                mlp.down_proj.codes.data_ptr(), s_dn.data_ptr(),
            )
            # free the separate un-concatenated tensors now held only by the concatenations
            sa.q_proj.codes = sa.k_proj.codes = sa.v_proj.codes = torch.empty(0)
            mlp.gate_proj.codes = mlp.up_proj.codes = torch.empty(0)
        torch.cuda.empty_cache()

    def _init_fast(self) -> bool:
        """Load the packed cache (no reverb_tts/transformers import). Fallback=False on any problem."""
        import json as _json
        try:
            manifest = _json.loads((FAST_CACHE / "manifest.json").read_text(encoding="utf-8"))
            blob = FAST_CACHE / "weights.bin"
            if blob.stat().st_size != manifest["blob_bytes"]:
                raise RuntimeError(f"weights.bin size {blob.stat().st_size} != manifest {manifest['blob_bytes']}")
            buf = bytearray(manifest["blob_bytes"])
            with blob.open("rb") as f:
                nread = f.readinto(buf)
            if nread != manifest["blob_bytes"]:
                raise RuntimeError(f"short read {nread} != {manifest['blob_bytes']}")
            mv = memoryview(buf)
            _dtype_map = {
                "int8": torch.int8,
                "uint8": torch.uint8,
                "int16": torch.int16,
                "int32": torch.int32,
                "int64": torch.int64,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            # Batch-upload all generator/embedding tensors in one HtoD DMA transfer,
            # preserving individual alignments at 16-byte boundaries.
            tensors = {}
            cpu_views = []
            for t in manifest["tensors"]:
                tdt = _dtype_map[t["dtype"]]
                elems = 1
                for dim in t["shape"]:
                    elems *= dim
                cpu_views.append((t, torch.frombuffer(mv, dtype=tdt, count=elems, offset=t["offset"]).reshape(t["shape"])))
            # Keep direct async CUDA transfers from the single host buffer (zero python copies).
            for t, tv in cpu_views:
                tensors[t["name"]] = tv.to("cuda")
            torch.backends.cudnn.benchmark = False
            self.lib = ctypes.CDLL(str(HERE / "libreverb_sm61.so"))
            self._bind_capi()
            self.gen_stream = torch.cuda.Stream()
            self.dec_stream = torch.cuda.Stream()
            self.ctx = self.lib.reverb_sm61_create(self.max_B, self.max_seq, self.max_F)
            self.lib.reverb_sm61_set_stream(self.ctx, ctypes.c_void_p(self.gen_stream.cuda_stream))
            self.lib.reverb_sm61_set_config(self.ctx, float(manifest["eps"]), float(manifest["theta"]))
            self._keepalive.extend([tensors["audio_emb_codes"], tensors["audio_emb_scale"],
                                    tensors["audio_heads"], tensors["final_norm"]])
            self.lib.reverb_sm61_set_globals(
                self.ctx, tensors["audio_emb_codes"].data_ptr(), tensors["audio_emb_scale"].data_ptr(),
                tensors["audio_heads"].data_ptr(), tensors["final_norm"].data_ptr())
            for i in range(24):
                p = f"layers.{i}."
                keys = ["in_norm", "post_norm", "q_norm", "k_norm", "w_qkv", "s_qkv",
                        "w_o", "s_o", "w_gu", "s_gu", "w_dn", "s_dn"]
                layer_tensors = [tensors[p + k] for k in keys]
                self._keepalive.extend(layer_tensors)
                self.lib.reverb_sm61_set_layer(self.ctx, i, *[t.data_ptr() for t in layer_tensors])
            sys.path.insert(0, str(HERE))
            from higgs_decoder import HiggsDecoderShell, _Snake1d
            if os.environ.get("REVERB_SM61_SNAKE", "1") != "0":
                _Snake1d._cuda_fn = self.lib.reverb_sm61_snake1d_f32
            else:
                _Snake1d._cuda_fn = None
            codec = HiggsDecoderShell()
            csd = torch.load(FAST_CACHE / "codec_decoder.pt", map_location="cpu", weights_only=True)
            codec.load_state_dict(csd, strict=True)
            codec.cuda().eval()
            audio_emb = _Int8EmbModule(tensors["audio_emb_codes"], tensors["audio_emb_scale"])
            fact = _FactEmbModule(tensors["text_table_codes"], tensors["text_table_scale"],
                                  tensors["text_project"])
            self.tts = _FastTTS(FAST_CACHE, codec, _TokenizerShim(FAST_CACHE / "tokenizer.json"), fact, audio_emb)
            torch.cuda.empty_cache()
            return True
        except Exception as e:
            print(f"[reverb_sm61] fast cache miss ({type(e).__name__}: {e}); falling back to load_int8", flush=True)
            self._keepalive.clear()
            return False

    def _bind_capi(self) -> None:
        c = self.lib
        c.reverb_sm61_create.restype = ctypes.c_void_p
        c.reverb_sm61_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        c.reverb_sm61_destroy.argtypes = [ctypes.c_void_p]
        c.reverb_sm61_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.reverb_sm61_set_config.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        c.reverb_sm61_set_globals.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
        c.reverb_sm61_set_layer.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 12
        c.reverb_sm61_last_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Stats)]
        c.reverb_sm61_generate_batch.restype = ctypes.c_int
        c.reverb_sm61_generate_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_int,
        ]
        c.reverb_sm61_snake1d_f32.restype = None
        c.reverb_sm61_snake1d_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]

    def close(self) -> None:
        if getattr(self, "ctx", None):
            torch.cuda.synchronize()
            self.lib.reverb_sm61_destroy(self.ctx)
            self.ctx = None
        self._keepalive.clear()
        self.tts = None
        torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _verbalize(self, text: str, lang: str) -> str:
        v = self._verbalizers.get(lang)
        if v is None:
            try:
                import verbalis
                v = verbalis.Verbalizer(lang)
            except Exception:
                v = False
            self._verbalizers[lang] = v
        return v.process(text) if v else text

    def load_preset_voice(self, name: str) -> VoiceState:
        st = self.tts.preset_voice(name)
        codes = st.codes.detach().to("cuda", dtype=torch.int64).reshape(8, -1).contiguous()
        frames = int(codes.shape[1])
        sp_frames = int(getattr(st, "speech_frames", None) or frames)
        return VoiceState(codes=codes, frames=frames, speech_frames=min(sp_frames, frames),
                          transcript=prepare_text(st.text), language=st.language)

    def load_clone_voice(self, wav_path: Path, ref_text: str, lang: str) -> VoiceState:
        """Disk-cached voice encoding (2 ms on cache hit, ~1.5 s once if WAV/transcript changed)."""
        wav_path = Path(wav_path)
        cache_path = wav_path.with_suffix(".reverb_voice.pt")
        sig = f"{wav_path.stat().st_mtime_ns}:{hashlib.sha256(ref_text.encode()).hexdigest()[:16]}:{lang}"
        if cache_path.is_file():
            try:
                blob = torch.load(cache_path, map_location="cuda", weights_only=True)
            except Exception:
                blob = {}  # corrupt voice cache: regenerate below
            if blob.get("sig") == sig:
                codes = blob["codes"].to("cuda", dtype=torch.int64).contiguous()
                return VoiceState(codes=codes, frames=int(codes.shape[1]),
                                  speech_frames=int(blob["speech_frames"]),
                                  transcript=blob["transcript"], language=lang)
        st = self.tts.voice(str(wav_path), ref_text, language=lang)
        codes = st.codes.detach().to("cuda", dtype=torch.int64).reshape(8, -1).contiguous()
        frames = int(codes.shape[1])
        sp_frames = int(getattr(st, "speech_frames", None) or frames)
        tr = prepare_text(st.text)
        torch.save({"sig": sig, "codes": codes.cpu(), "speech_frames": min(sp_frames, frames),
                    "transcript": tr}, cache_path)
        return VoiceState(codes=codes, frames=frames, speech_frames=min(sp_frames, frames),
                          transcript=tr, language=lang)

    @torch.inference_mode()
    def _build_prefix_embeddings(
        self, texts: list[str], voice: VoiceState, lang: str
    ) -> tuple[torch.Tensor, list[int], list[int]]:
        """Padded [B, P_max, 1024] FP32 prefix embeddings (text + reference frames)."""
        B = len(texts)
        tok = self.tts.tokenizer
        emb_text = self.tts.network.llm.embed_tokens
        emb_aud = self.tts.network.audio_embeddings

        # Reference audio frame embeddings once [R, 1024], shared across all B items
        R = voice.frames
        offsets = (torch.arange(8, device="cuda", dtype=torch.int64) * 1025).unsqueeze(1)
        ref_ids = (voice.codes + offsets).reshape(-1)
        ref_emb = emb_aud(ref_ids).reshape(8, R, 1024).sum(dim=0)  # [R, 1024]

        t_embs, P_lens = [], []
        for part in texts:
            prompt = (f"<|denoise|><|lang_start|>{lang}<|lang_end|>"
                      f"<|instruct_start|>None<|instruct_end|>"
                      f"<|text_start|>{voice.transcript} {part}<|text_end|>")
            ids = tok.encode(prompt, add_special_tokens=False)
            t_ids = torch.tensor(ids, device="cuda", dtype=torch.int64)
            t_embs.append(emb_text(t_ids))  # [T_b, 1024]
            P_lens.append(len(ids) + R)

        P_max = max(P_lens)
        prefix = torch.zeros(B, P_max, 1024, device="cuda", dtype=torch.float32)
        for b, te in enumerate(t_embs):
            T = te.shape[0]
            prefix[b, :T] = te
            prefix[b, T: T + R] = ref_emb
        return prefix.contiguous(), P_lens, [R] * B

    @torch.inference_mode()
    def generate_codes_batch(
        self, texts: list[str], voice: VoiceState, lang: str,
        speed: float = 1.0, steps: int = 6, seeds: list[int] | None = None,
        sync_end: bool = True,
    ) -> tuple[torch.Tensor, list[int]]:
        """Generate [B, 8, F_max] int32 codes in VRAM on self.gen_stream."""
        B = len(texts)
        assert 1 <= B <= self.max_B
        clean_parts = [prepare_text(self._verbalize(t, lang)) for t in texts]
        F_lens = [
            max(1, int(round(estimate_frames(p, voice.transcript, voice.speech_frames) / speed)))
            for p in clean_parts
        ]
        F_max = max(F_lens)
        seeds = seeds if seeds is not None else [42 + i for i in range(B)]

        with torch.cuda.stream(self.gen_stream):
            prefix_emb, P_lens, R_lens = self._build_prefix_embeddings(clean_parts, voice, lang)
            out_codes = torch.empty(B, 8, F_max, device="cuda", dtype=torch.int32)

            c_P = (ctypes.c_int32 * B)(*P_lens)
            c_R = (ctypes.c_int32 * B)(*R_lens)
            c_F = (ctypes.c_int32 * B)(*F_lens)
            c_S = (ctypes.c_uint32 * B)(*seeds)
            rc = self.lib.reverb_sm61_generate_batch(
                self.ctx, B, prefix_emb.shape[1], F_max,
                prefix_emb.data_ptr(), c_P, c_R, c_F, c_S,
                int(steps), 0.25, 0.1, 5.0, 5.0, 1.0, 0.5,
                out_codes.data_ptr(), 1 if sync_end else 0,
            )
            if rc != 0:
                raise RuntimeError(f"reverb_sm61_generate_batch failed (rc={rc}): "
                                   f"B={B}, P_max={prefix_emb.shape[1]}, F_max={F_max}")
        return out_codes, F_lens

    @torch.inference_mode()
    def _decode_exact_items(
        self, codes_gpu: torch.Tensor, F_lens: list[int], wait_event: torch.cuda.Event | None = None
    ) -> list[np.ndarray]:
        """Decode each item at its exact frame length F_b on self.dec_stream (no tail padding)."""
        import time as _time
        _t0 = _time.perf_counter()
        wavs_gpu = []
        with torch.cuda.stream(self.dec_stream):
            if wait_event is not None:
                self.dec_stream.wait_event(wait_event)
            for b, F in enumerate(F_lens):
                item_codes = codes_gpu[b: b + 1, :, :F].to(torch.long)
                w = self.tts.codec.decode(item_codes)
                if hasattr(w, "audio_values"):
                    w = w.audio_values
                wavs_gpu.append(w.reshape(-1))
        self.dec_stream.synchronize()
        out = []
        for w in wavs_gpu:
            pcm = w.detach().cpu().numpy().astype(np.float32)
            out.append(trim_silence(cut_end_burst(pcm, SR), SR))
        self._last_decode_ms = (_time.perf_counter() - _t0) * 1000.0
        return out

    def generate_many(
        self, texts: list[str], voice: VoiceState, lang: str,
        speed: float = 1.0, steps: int = 6, batch_size: int = 4, base_seed: int = 42,
    ) -> list[np.ndarray]:
        """Sort by estimated length, pack B items/batch, overlap Stream-1 cuDNN decode with batch k+1."""
        if not texts:
            return []
        indexed = sorted(enumerate(texts), key=lambda kv: len(kv[1]))
        batches = [indexed[i: i + batch_size] for i in range(0, len(indexed), batch_size)]
        results: list[np.ndarray | None] = [None] * len(texts)

        # ctypes releases the GIL inside generate_batch, so the decode of batch k
        # runs on dec_stream while the generator computes batch k+1.
        with ThreadPoolExecutor(max_workers=1) as dec_pool:
            prev_fut = None
            for batch in batches:
                orig_ids = [idx for idx, _ in batch]
                b_texts = [txt for _, txt in batch]
                b_seeds = [base_seed + idx for idx in orig_ids]

                codes_gpu, F_lens = self.generate_codes_batch(
                    b_texts, voice, lang, speed=speed, steps=steps, seeds=b_seeds, sync_end=False
                )
                ready_ev = torch.cuda.Event()
                ready_ev.record(self.gen_stream)
                if prev_fut is not None:
                    p_ids, p_pcms = prev_fut.result()
                    for oid, pcm in zip(p_ids, p_pcms):
                        results[oid] = pcm
                prev_fut = dec_pool.submit(
                    lambda ids, c, fl, ev: (ids, self._decode_exact_items(c, fl, wait_event=ev)),
                    orig_ids, codes_gpu, F_lens, ready_ev)

            if prev_fut is not None:
                p_ids, p_pcms = prev_fut.result()
                for oid, pcm in zip(p_ids, p_pcms):
                    results[oid] = pcm

        return [r for r in results if r is not None]

    def last_stats(self) -> dict[str, float]:
        st = _Stats()
        self.lib.reverb_sm61_last_stats(self.ctx, ctypes.byref(st))
        return {"prefix_ms": st.prefix_ms, "passes_ms": st.passes_ms, "total_ms": st.total_ms,
                "sampler_ms": st.sampler_ms, "gemm_ms": st.gemm_ms, "attn_ms": st.attn_ms,
                "glue_ms": st.glue_ms, "sampler_sync_ms": st.sampler_sync_ms,
                "decode_ms": getattr(self, "_last_decode_ms", 0.0)}
