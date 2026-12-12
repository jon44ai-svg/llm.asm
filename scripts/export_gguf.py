#!/usr/bin/env python3
"""
Export a GGUF Q4_K_M model into .asmbin v3 (native packed Q4_K/Q6_K).

Design (see docs/cpu-inference/data/native-q4k-report.md):
  - Weights stay 4/6-bit packed VERBATIM: for every matrix tensor the raw
    GGUF bytes (144B blocks for Q4_K, 210B blocks for Q6_K) are copied
    byte-for-byte. No float round-trip for weights.
  - Norm tensors are copied verbatim as F32 (they are F32 in the GGUF).
  - The v3 file requires EVERY matrix to share one packed block size
    (homogeneous tags): stride(K) = K/256 * blk_bytes with blk_bytes in
    {144 (tag 2 = Q4_K), 210 (tag 3 = Q6_K)}. The engine validates this.
    Qwen3-0.6B-Q4_K_M is NOT homogeneous (most layers Q4_K, some Q6_K in
    v/down), so it is rejected here; use --allow-mixed to emit the file
    anyway with a per-layer kind table (the engine then rejects it at load
    for non-homogeneous layers -- kept for offline tooling only).
    A truly homogeneous input (e.g. a pure Q4_K GGUF) exports cleanly.
  - Tokenizer: existing build_tokenizer_blob() from export_weights.py,
    fed by models/qwen3-0.6b-bf16/tokenizer.json (BF16 HF tokenizer.json,
    same vocab/merges the Q8_0 control artifact was built from).
  - Header: version 3, flags = TIED|QK_NORM|KQUANT, and HDR_OFF_LM_HEAD
    (offset 112) carries the offset of the kind table:
      byte 0      = embed tag (2=Q4_K, 3=Q6_K)
      bytes 1..2L = per-layer uint16 words; bits [2i, 2i+1] = tag of
                    matrix i in order (q, k, v, o, gate, up, down)
    The kind table lives at the tail of the file (after final norm),
    64-byte aligned.
  - Layer layout mirrors export_weights.py exactly (4 F32 norms, then
    q,k,v,o,gate,up,down with per-tensor ALIGN64 between tensors, fixed
    layer stride incl. trailing pad64). Packed rows are contiguous
    K/256 blocks with NO per-row padding (GGUF native row layout), so
    q/k/v and gate/up stay physically contiguous for fused matmuls;
    ALIGN64 between tensors keeps 64B alignment of each tensor start.
"""

import argparse
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew
from gguf_import import GGUF, TYPE_NAME

MAGIC = b"ASML"
VERSION_V3 = 3
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_KQUANT = 8
HEADER_SIZE = 128

TAG_Q4K = 2
TAG_Q6K = 3
BLK_BYTES = {TAG_Q4K: 144, TAG_Q6K: 210}


def align64(n):
    return (n + 63) & ~63


def pad64(f):
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def tensor_raw_bytes(gguf, name):
    """(byte_length, slice-getter) for one GGUF tensor's packed payload."""
    dims, typ, _off = gguf.tensors[name]
    tname = TYPE_NAME.get(typ, str(typ))
    total = 1
    for d in dims:
        total *= d
    if tname == "F32":
        nbytes = total * 4
    elif tname == "F16":
        nbytes = total * 2
    elif tname == "Q4_K":
        nbytes = total // 256 * 144
    elif tname == "Q6_K":
        nbytes = total // 256 * 210
    else:
        raise ValueError(f"{name}: unsupported GGUF type {tname} for v3 export")
    return tname, dims, nbytes


def copy_tensor(out, gguf, name, dst):
    """Copy packed bytes verbatim. dst = file-like opened 'r+b' mmap slice."""
    tname, dims, nbytes = tensor_raw_bytes(gguf, name)
    _d, _t, off = gguf.tensors[name]
    start = gguf.data_start + off
    out.write(gguf._mm[start:start + nbytes].tobytes())
    return tname, dims


def main():
    ap = argparse.ArgumentParser(description="Export GGUF Q4_K_M -> .asmbin v3 (packed Q4_K/Q6_K)")
    ap.add_argument("--gguf", default="models/gguf/Qwen3-0.6B-Q4_K_M.gguf")
    ap.add_argument("--out", default="models/qwen3-0.6b-q4k.asmbin")
    ap.add_argument("--tokenizer-json", default="models/qwen3-0.6b-bf16/tokenizer.json")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--allow-mixed", action="store_true",
                    help="Emit even if per-layer tags are not homogeneous "
                         "(engine will reject at load; offline tooling only)")
    args = ap.parse_args()

    t0 = time.time()
    g = GGUF(args.gguf)

    dim = int(g.kv["qwen3.embedding_length"])
    hidden_dim = int(g.kv["qwen3.feed_forward_length"])
    n_layers = int(g.kv["qwen3.block_count"])
    n_heads = int(g.kv["qwen3.attention.head_count"])
    n_kv_heads = int(g.kv["qwen3.attention.head_count_kv"])
    head_dim = int(g.kv["qwen3.attention.key_length"])
    context = int(g.kv.get("qwen3.context_length", 40960))
    rms_eps = float(g.kv["qwen3.attention.layer_norm_rms_epsilon"])
    rope_theta = float(g.kv["qwen3.rope.freq_base"])
    max_seq = min(args.max_seq_len, context)

    # vocab from token_embd dims [dim, vocab]
    emb_dims = g.tensors["token_embd.weight"][0]
    assert emb_dims[0] == dim, f"token_embd dims {emb_dims} vs dim={dim}"
    vocab_size = int(emb_dims[1])

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    LAYER_MATS = [
        ("attn_q", (q_dim, dim)),
        ("attn_k", (kv_dim, dim)),
        ("attn_v", (kv_dim, dim)),
        ("attn_output", (dim, q_dim)),
        ("ffn_gate", (hidden_dim, dim)),
        ("ffn_up", (hidden_dim, dim)),
        ("ffn_down", (dim, hidden_dim)),
    ]

    def tag_of(name):
        tname, dims, _nb = tensor_raw_bytes(g, name)
        if tname == "Q4_K":
            return TAG_Q4K
        if tname == "Q6_K":
            return TAG_Q6K
        raise ValueError(f"{name}: type {tname} not Q4_K/Q6_K (v3 packed-only)")

    emb_tag = tag_of("token_embd.weight")
    layer_words = []
    for l in range(n_layers):
        word = 0
        for i, (suffix, _shape) in enumerate(LAYER_MATS):
            word |= tag_of(f"blk.{l}.{suffix}.weight") << (2 * i)
        layer_words.append(word)

    homogeneous = all(w == layer_words[0] for w in layer_words)
    print(f"embed tag={emb_tag} ({'Q4_K' if emb_tag == 2 else 'Q6_K'}), "
          f"homogeneous={homogeneous}")
    for l in range(n_layers):
        tags = [(layer_words[l] >> (2 * i)) & 3 for i in range(7)]
        print(f"  layer {l}: tags={tags} word=0x{layer_words[l]:04x}")
    if not homogeneous and not args.allow_mixed:
        print("\nERROR: per-layer tags are NOT homogeneous; v3 engine requires one "
              "block size for all layers (fixed-stride walk). Qwen3-0.6B-Q4_K_M "
              "mixes Q4_K/Q6_K per layer. Re-run with --allow-mixed to emit a "
              "tooling-only artifact, or supply a homogeneous GGUF.")
        sys.exit(2)

    for name in ("output_norm.weight",):
        tname, dims, _ = tensor_raw_bytes(g, name)
        assert tname == "F32" and dims == [dim], (name, tname, dims)
    for l in range(n_layers):
        for suffix, nd in (("attn_norm", [dim]), ("ffn_norm", [dim]),
                           ("attn_q_norm", [head_dim]), ("attn_k_norm", [head_dim])):
            tname, dims, _ = tensor_raw_bytes(g, f"blk.{l}.{suffix}.weight")
            assert tname == "F32" and dims == nd, (f"blk.{l}.{suffix}", tname, dims)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tok_blob = ew.build_tokenizer_blob(args.tokenizer_json, vocab_size)

    with open(args.out, "wb") as out:
        out.write(b"\x00" * HEADER_SIZE)

        off_tokenizer = pad64(out)
        out.write(tok_blob)

        off_embed = pad64(out)
        copy_tensor(out, g, "token_embd.weight", out)

        off_layers = pad64(out)
        layer_stride = 0
        for l in range(n_layers):
            layer_start = pad64(out)
            p = f"blk.{l}"
            copy_tensor(out, g, f"{p}.attn_norm.weight", out)
            copy_tensor(out, g, f"{p}.attn_q_norm.weight", out)
            copy_tensor(out, g, f"{p}.attn_k_norm.weight", out)
            copy_tensor(out, g, f"{p}.ffn_norm.weight", out)
            for suffix, _shape in LAYER_MATS:
                pad64(out)
                copy_tensor(out, g, f"{p}.{suffix}.weight", out)
            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if l == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride or args.allow_mixed, \
                    f"Layer {l} stride {this_stride} != {layer_stride} (non-homogeneous? use --allow-mixed)"
            if (l + 1) % 7 == 0 or l == n_layers - 1:
                print(f"  Exported layer {l + 1}/{n_layers} (stride={layer_stride:,} B)")

        off_final_norm = pad64(out)
        copy_tensor(out, g, "output_norm.weight", out)

        # Kind table at tail: [embed tag][layer0 word]...[layerN-1 word]
        off_kinds = pad64(out)
        kinds = bytes([emb_tag]) + b"".join(struct.pack("<H", w) for w in layer_words)
        out.write(kinds)
        file_size = pad64(out)

        flags = FLAG_TIED_EMB | FLAG_QK_NORM | FLAG_KQUANT
        eos_1, eos_2 = 151645, 151643
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQ16s",
            MAGIC, VERSION_V3, dim, hidden_dim, n_layers, n_heads,
            n_kv_heads, head_dim, vocab_size, max_seq,
            rms_eps, rope_theta, eos_1, eos_2, ew.HT_MASK, flags,
            off_tokenizer, off_embed, off_layers, layer_stride,
            off_final_norm, file_size,
            # 16 reserved bytes -> hdr[112:120] = kind-table offset,
            # hdr[120:128] = zeros (struct 'Q' + 8 pad via trailing 16s:
            # first 8 of the 16s are overwritten below with the offset)
            b"\x00" * 16,
        )
        assert len(header) == HEADER_SIZE
        # patch kind-table offset into bytes 112..119
        header = header[:112] + struct.pack("<Q", off_kinds) + header[120:]
        out.seek(0)
        out.write(header)

    dt = time.time() - t0
    print(f"\nExport complete: {args.out}")
    print(f"  Format       : .asmbin v3 (flags=0x{flags:x} KQUANT, homogeneous={homogeneous})")
    print(f"  GGUF source  : {args.gguf} (packed bytes copied verbatim)")
    print(f"  Tokenizer    : {args.tokenizer_json}")
    print(f"  Total size   : {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_kinds    : {off_kinds:,}")
    print(f"  off_final_nrm: {off_final_norm:,}")
    print(f"  Elapsed      : {dt:.2f} s")


if __name__ == "__main__":
    main()
