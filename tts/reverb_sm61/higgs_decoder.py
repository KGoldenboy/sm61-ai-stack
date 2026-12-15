"""Minimal HiggsAudioV2 tokenizer DECODER shell (quantizer + fc2 + DAC acoustic_decoder).

Replicates the decode path of transformers' HiggsAudioV2TokenizerModel using only torch,
so the fast cached engine never imports `transformers` or `reverb_tts`. Architecture and
state_dict key names mirror transformers' modeling_higgs_audio_v2_tokenizer / modeling_dac
(including _adjust_dac_decoder: ConvTranspose output_padding=stride%2, final tanh removed).
Decode logic (model.decode): codes -> RVQ decode (sum of project_out(codebook[code]))
-> fc2 -> DAC decoder.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Codebook(nn.Module):
    def __init__(self, codebook_size=1024, codebook_dim=64):
        super().__init__()
        embed = torch.zeros(codebook_size, codebook_dim)
        self.codebook_size = codebook_size
        self.register_buffer("inited", torch.Tensor([True]))
        self.register_buffer("cluster_size", torch.zeros(codebook_size))
        self.register_buffer("embed", embed)
        self.register_buffer("embed_avg", embed.clone())

    def decode(self, embed_ind):
        return F.embedding(embed_ind.to(self.embed.device), self.embed)


class _VQ(nn.Module):
    def __init__(self, hidden=1024, codebook_dim=64, codebook_size=1024):
        super().__init__()
        self.codebook = _Codebook(codebook_size, codebook_dim)
        self.project_in = nn.Linear(hidden, codebook_dim)
        self.project_out = nn.Linear(codebook_dim, hidden)

    def decode(self, embed_ind):
        q = self.codebook.decode(embed_ind)
        q = self.project_out(q)
        return q.permute(0, 2, 1)


class _RVQ(nn.Module):
    def __init__(self, num_quantizers=8):
        super().__init__()
        self.quantizers = nn.ModuleList([_VQ() for _ in range(num_quantizers)])

    def decode(self, codes):
        # codes: [num_quantizers, B, T]
        out = torch.full((), 0.0, device=codes.device, dtype=torch.float32)
        for i, indices in enumerate(codes):
            out = out + self.quantizers[i].decode(indices).to(codes.device)
        return out


class _Snake1d(nn.Module):
    _cuda_fn = None

    def __init__(self, hidden_dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, hidden_dim, 1))
        self._a1d = None
        self._ia1d = None

    def forward(self, x):
        shape = x.shape
        x3 = x.reshape(shape[0], shape[1], -1)
        fn = _Snake1d._cuda_fn
        if fn is not None and x3.is_cuda and x3.dtype == torch.float32:
            if not x3.is_contiguous():
                x3 = x3.contiguous()
            if self._a1d is None or self._a1d.device != x3.device:
                a = self.alpha.detach().reshape(-1).contiguous()
                self._a1d = a
                self._ia1d = (a + 1e-9).reciprocal().contiguous()
            out = torch.empty_like(x3)
            fn(
                x3.data_ptr(),
                self._a1d.data_ptr(),
                self._ia1d.data_ptr(),
                out.data_ptr(),
                int(x3.shape[0]),
                int(x3.shape[1]),
                int(x3.shape[2]),
                torch.cuda.current_stream(x3.device).cuda_stream,
            )
            return out.reshape(shape)
        x3 = x3 + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x3).pow(2)
        return x3.reshape(shape)


class _ResUnit(nn.Module):
    def __init__(self, dimension, dilation=1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.snake1 = _Snake1d(dimension)
        self.conv1 = nn.Conv1d(dimension, dimension, kernel_size=7, dilation=dilation, padding=pad)
        self.snake2 = _Snake1d(dimension)
        self.conv2 = nn.Conv1d(dimension, dimension, kernel_size=1)

    def forward(self, x):
        out = self.conv1(self.snake1(x))
        out = self.conv2(self.snake2(out))
        padding = (x.shape[-1] - out.shape[-1]) // 2
        if padding > 0:
            x = x[..., padding:-padding]
        return x + out


class _DecBlock(nn.Module):
    def __init__(self, stride, stride_index, decoder_hidden=1024):
        super().__init__()
        input_dim = decoder_hidden // 2**stride_index
        output_dim = decoder_hidden // 2 ** (stride_index + 1)
        self.snake1 = _Snake1d(input_dim)
        self.conv_t1 = nn.ConvTranspose1d(
            input_dim, output_dim, kernel_size=2 * stride, stride=stride,
            padding=math.ceil(stride / 2), output_padding=(stride % 2,))
        self.res_unit1 = _ResUnit(output_dim, dilation=1)
        self.res_unit2 = _ResUnit(output_dim, dilation=3)
        self.res_unit3 = _ResUnit(output_dim, dilation=9)

    def forward(self, x):
        x = self.snake1(x)
        x = self.conv_t1(x)
        x = self.res_unit1(x)
        x = self.res_unit2(x)
        x = self.res_unit3(x)
        return x


class _DacDecoder(nn.Module):
    def __init__(self, hidden=256, decoder_hidden=1024, ratios=(8, 5, 4, 2, 3)):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, decoder_hidden, kernel_size=7, padding=3)
        self.block = nn.ModuleList(
            [_DecBlock(s, i, decoder_hidden) for i, s in enumerate(ratios)])
        out_dim = decoder_hidden // 2 ** len(ratios)
        self.snake1 = _Snake1d(out_dim)
        self.conv2 = nn.Conv1d(out_dim, 1, kernel_size=7, padding=3)
        self.tanh = nn.Identity()  # Higgs _adjust_dac_decoder removes final tanh

    def forward(self, x):
        x = self.conv1(x)
        for layer in self.block:
            x = layer(x)
        x = self.snake1(x)
        x = self.conv2(x)
        return self.tanh(x)


class HiggsDecoderShell(nn.Module):
    """Drop-in for gpu_codec.decode(codes [B,8,T] long) -> waveform [B,1,T'] tensor."""

    def __init__(self):
        super().__init__()
        self.quantizer = _RVQ()
        self.fc2 = nn.Linear(1024, 256)
        self.acoustic_decoder = _DacDecoder()

    def decode(self, audio_codes):
        codes = audio_codes.transpose(0, 1)          # [8, B, T]
        quantized = self.quantizer.decode(codes)     # [B, 1024, T]
        quantized_acoustic = self.fc2(quantized.transpose(1, 2)).transpose(1, 2)
        return self.acoustic_decoder(quantized_acoustic)
