"""Pure-Python deterministic GGUF v3 tiny LLaMA model fixture for testing."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_ALIGN = 32

_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_GGML_TYPE_F32 = 0


def _gpt2_byte_to_unicode_vocab() -> List[str]:
    """Match the exact 256-entry GPT-2 byte-to-Unicode table used by BpeEngine."""
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(0xA1, 0xAC + 1))
    bs += list(range(0xAE, 0xFF + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    mapping = {b: chr(c) for b, c in zip(bs, cs)}
    return [mapping[b] for b in range(256)]


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pad_buf(buf: bytearray, align: int = _GGUF_ALIGN) -> None:
    rem = len(buf) % align
    if rem != 0:
        buf.extend(b"\x00" * (align - rem))


def _make_1d(n: int, seed_offset: int, value_base: float = 1.0) -> bytes:
    vals = [
        value_base + 0.05 * math.sin(float(i + 1 + seed_offset) * 0.17)
        for i in range(n)
    ]
    return struct.pack(f"<{n}f", *vals)


def _make_2d(ne0: int, ne1: int, seed_offset: int, scale: float = 0.08) -> bytes:
    count = ne0 * ne1
    vals = [
        scale * math.sin(float(i + 1) * 0.13 + float(seed_offset) * 0.37)
        for i in range(count)
    ]
    return struct.pack(f"<{count}f", *vals)


def write_tiny_llama_gguf(
    out_path: str | Path,
    n_layers: int = 6,
    d_model: int = 64,
    d_ff: int = 128,
    n_heads: int = 4,
    n_kv_heads: int = 2,
) -> Path:
    """Create a valid deterministic tiny LLaMA GGUF file (F32) for tests."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    d_head = d_model // n_heads
    q_dim = n_heads * d_head
    kv_dim = n_kv_heads * d_head

    tokens = _gpt2_byte_to_unicode_vocab() + ["<|bos|>", "<|endoftext|>", "ll", "lo"]
    vocab_size = len(tokens)  # 260
    bos_id = 256
    eos_id = 257
    token_types = [1] * 256 + [3, 3, 1, 1]
    merges = ["l l", "l o"]

    kvs: List[Tuple[str, int, bytes]] = [
        ("general.architecture", _GGUF_TYPE_STRING, _pack_str("llama")),
        ("general.name", _GGUF_TYPE_STRING, _pack_str("tiny-test-llama")),
        ("llama.block_count", _GGUF_TYPE_UINT32, struct.pack("<I", n_layers)),
        ("llama.embedding_length", _GGUF_TYPE_UINT32, struct.pack("<I", d_model)),
        ("llama.feed_forward_length", _GGUF_TYPE_UINT32, struct.pack("<I", d_ff)),
        ("llama.attention.head_count", _GGUF_TYPE_UINT32, struct.pack("<I", n_heads)),
        ("llama.attention.head_count_kv", _GGUF_TYPE_UINT32, struct.pack("<I", n_kv_heads)),
        ("llama.context_length", _GGUF_TYPE_UINT32, struct.pack("<I", 512)),
        ("llama.attention.layer_norm_rms_epsilon", _GGUF_TYPE_FLOAT32, struct.pack("<f", 1e-5)),
        ("llama.rope.dimension_count", _GGUF_TYPE_UINT32, struct.pack("<I", d_head)),
        ("llama.rope.freq_base", _GGUF_TYPE_FLOAT32, struct.pack("<f", 10000.0)),
        ("tokenizer.ggml.model", _GGUF_TYPE_STRING, _pack_str("gpt2")),
        ("tokenizer.ggml.pre", _GGUF_TYPE_STRING, _pack_str("default")),
        (
            "tokenizer.ggml.tokens",
            _GGUF_TYPE_ARRAY,
            struct.pack("<IQ", _GGUF_TYPE_STRING, len(tokens))
            + b"".join(_pack_str(t) for t in tokens),
        ),
        (
            "tokenizer.ggml.token_type",
            _GGUF_TYPE_ARRAY,
            struct.pack("<IQ", _GGUF_TYPE_INT32, len(token_types))
            + struct.pack(f"<{len(token_types)}i", *token_types),
        ),
        (
            "tokenizer.ggml.merges",
            _GGUF_TYPE_ARRAY,
            struct.pack("<IQ", _GGUF_TYPE_STRING, len(merges))
            + b"".join(_pack_str(m) for m in merges),
        ),
        ("tokenizer.ggml.bos_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", bos_id)),
        ("tokenizer.ggml.eos_token_id", _GGUF_TYPE_UINT32, struct.pack("<I", eos_id)),
    ]

    # Build tensors: (name, ne_tuple, raw_bytes)
    tensors: List[Tuple[str, Tuple[int, ...], bytes]] = []

    # Embedding table [d_model, vocab_size]
    tensors.append(("token_embd.weight", (d_model, vocab_size), _make_2d(d_model, vocab_size, 11, scale=0.15)))
    tensors.append(("output_norm.weight", (d_model,), _make_1d(d_model, 23, value_base=1.0)))

    # Output projection [d_model, vocab_size]: bias ASCII printable rows slightly above control tokens
    # so greedy decode emits multiple clean ASCII tokens instead of stopping immediately on EOT.
    out_w: List[float] = []
    for row in range(vocab_size):
        row_scale = 0.20 if (ord("a") <= row <= ord("z") or row == ord(" ")) else 0.05
        if row in (bos_id, eos_id):
            row_scale = -0.35
        for col in range(d_model):
            val = row_scale * math.cos(float(row * 17 + col * 5 + 3) * 0.11)
            if row in (bos_id, eos_id):
                val -= 0.25
            out_w.append(val)
    tensors.append(
        ("output.weight", (d_model, vocab_size), struct.pack(f"<{len(out_w)}f", *out_w))
    )

    for l in range(n_layers):
        s = (l + 1) * 100
        tensors.append((f"blk.{l}.attn_norm.weight", (d_model,), _make_1d(d_model, s + 1)))
        tensors.append((f"blk.{l}.attn_q.weight", (d_model, q_dim), _make_2d(d_model, q_dim, s + 2)))
        tensors.append((f"blk.{l}.attn_k.weight", (d_model, kv_dim), _make_2d(d_model, kv_dim, s + 3)))
        tensors.append((f"blk.{l}.attn_v.weight", (d_model, kv_dim), _make_2d(d_model, kv_dim, s + 4)))
        tensors.append((f"blk.{l}.attn_output.weight", (q_dim, d_model), _make_2d(q_dim, d_model, s + 5)))
        tensors.append((f"blk.{l}.ffn_norm.weight", (d_model,), _make_1d(d_model, s + 6)))
        tensors.append((f"blk.{l}.ffn_gate.weight", (d_model, d_ff), _make_2d(d_model, d_ff, s + 7)))
        tensors.append((f"blk.{l}.ffn_up.weight", (d_model, d_ff), _make_2d(d_model, d_ff, s + 8)))
        tensors.append((f"blk.{l}.ffn_down.weight", (d_ff, d_model), _make_2d(d_ff, d_model, s + 9)))

    header = bytearray()
    header.extend(_GGUF_MAGIC)
    header.extend(struct.pack("<IQq", _GGUF_VERSION, len(tensors), len(kvs)))

    for key, kv_type, payload in kvs:
        header.extend(_pack_str(key))
        header.extend(struct.pack("<I", kv_type))
        header.extend(payload)

    data_blob = bytearray()
    for name, dims, raw in tensors:
        offset = len(data_blob)
        header.extend(_pack_str(name))
        header.extend(struct.pack("<I", len(dims)))
        for dim in dims:
            header.extend(struct.pack("<q", dim))
        header.extend(struct.pack("<IQ", _GGML_TYPE_F32, offset))
        data_blob.extend(raw)
        _pad_buf(data_blob, _GGUF_ALIGN)

    _pad_buf(header, _GGUF_ALIGN)

    with path.open("wb") as fh:
        fh.write(header)
        fh.write(data_blob)

    return path
