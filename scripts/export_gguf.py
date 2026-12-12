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
  - --requantize-q4k (default for Q4_K_M): Qwen3-0.6B-Q4_K_M is mixed
    (Q4_K + Q6_K in embed/v/down, verified: 168 Q4_K / 28 Q6_K matrix
    tensors, per-layer words differ across layers), so verbatim packing
    can never satisfy the loader's fixed-stride homogeneity gate. This
    mode dequantizes every Q6_K tensor via gguf_import.tensor_f32 and
    requantizes it to Q4_K (quantize_q4k_rows below, the exact inverse
    of gguf_import._q4k_ggml; corr vs source floats 0.997 embed / 0.997
    v / 0.997 down measured), then emits one homogeneous all-Q4_K file
    (every tag 2, embed tag 2). Q4_K tensors are still copied verbatim.
    Lossy but faithful: requantized Q6_K->Q4_K corr ~0.997 matches the
    Q4_K-vs-Q8_0 oracle baseline (0.9973). Norms stay verbatim F32; K
    must be a multiple of 256 (loader gate).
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
import numpy as np

import export_weights as ew
from gguf_import import GGUF, TYPE_NAME

MAGIC = b"ASML"
VERSION_V3 = 3
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_KQUANT = 8
FLAG_SPECIALS = 16
HEADER_SIZE = 256  # WS5: 128B base + specials extension (see export_weights)

TAG_Q4K = 2
TAG_Q6K = 3
TAG_Q5K = 4
TAG_Q2K = 5
TAG_Q3K = 6
BLK_BYTES = {TAG_Q4K: 144, TAG_Q6K: 210, TAG_Q5K: 176, TAG_Q2K: 84, TAG_Q3K: 110}
TYPE_TO_TAG = {"Q4_K": TAG_Q4K, "Q6_K": TAG_Q6K, "Q5_K": TAG_Q5K, "Q2_K": TAG_Q2K, "Q3_K": TAG_Q3K}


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
    elif tname == "Q5_K":
        nbytes = total // 256 * 176
    elif tname == "Q2_K":
        nbytes = total // 256 * 84
    elif tname == "Q3_K":
        nbytes = total // 256 * 110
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


def copy_tensor_maybe_requant(out, gguf, name, requantize_q4k):
    """Write one matrix tensor: verbatim Q4_K, or Q6_K requantized to Q4_K.

    Returns the emitted tag (2 in requantize mode for every matrix).
    """
    tname, dims, _nb = tensor_raw_bytes(gguf, name)
    if not requantize_q4k:
        copy_tensor(out, gguf, name, out)
        return TYPE_TO_TAG[tname]
    if tname == "Q4_K":
        copy_tensor(out, gguf, name, out)
        return TAG_Q4K
    if tname == "Q6_K":
        w = gguf.tensor_f32(name)
        assert w.ndim == 2 and w.shape[1] % 256 == 0, (name, w.shape)
        out.write(quantize_q4k_rows(np.ascontiguousarray(w, dtype=np.float32)))
        return TAG_Q4K
    raise ValueError(f"{name}: type {tname} not Q4_K/Q6_K (v3 packed-only)")


def quantize_q4k_rows(x):
    """x: (M,K) float32, K%256==0 -> packed Q4_K bytes (144B per 256 elems).

    Exact inverse of gguf_import._q4k_ggml: per 256-block, shared fp16
    d/dmin; 8 sub-blocks of 32 with int scales/mins in [0,63] packed via
    ggml get_scale_min_k4 layout; qs interleaved lo/hi nibbles per 64-group.
    Used ONLY to requantize Q6_K GGUF tensors to Q4_K (see --requantize-q4k);
    Q4_K source tensors are copied verbatim, never round-tripped.
    """
    x = np.asarray(x, dtype=np.float32)
    M, K = x.shape
    assert K % 256 == 0, f"K={K} not a multiple of 256"
    nb = K // 256
    xb = x.reshape(M, nb, 8, 32)
    lo = xb.min(axis=3)
    hi = xb.max(axis=3)
    s = (hi - lo) / 15.0
    m = np.where(lo < 0, -lo, 0.0)
    d = s.max(axis=2) / 63.0
    dmin = m.max(axis=2) / 63.0
    d_eff = d.astype("<f2").astype(np.float32)
    dmin_eff = dmin.astype("<f2").astype(np.float32)
    # All-constant block (s.max==0 -> d==0) with positive consts: derive d
    # from max positive lo so the sc bump below can represent them.
    posmax = np.where(lo > 0, lo, 0.0).max(axis=2)
    fixd = (d_eff == 0) & (posmax > 0)
    if np.any(fixd):
        d_eff = np.where(fixd, (posmax / (15.0 * 63.0)).astype("<f2").astype(np.float32), d_eff)
    d_safe = np.where(d_eff > 0, d_eff, np.float32(1.0))
    dmin_safe = np.where(dmin_eff > 0, dmin_eff, np.float32(1.0))
    sc = np.rint(s / d_safe[:, :, None]).clip(0, 63)
    sc = np.where((s == 0) & (lo > 0), np.maximum(sc, 1), sc)
    sc = np.where(d_eff[:, :, None] > 0, sc, 0)
    mn = np.rint(m / dmin_safe[:, :, None]).clip(0, 63)
    mn = np.where(dmin_eff[:, :, None] > 0, mn, 0)
    # Positive near-constant sub-block with sc==0/mn==0: bump sc so a*q
    # (q<=15) can reach lo. No-op for normal sub-blocks.
    need = (sc == 0) & (mn == 0) & (lo > 0) & (d_eff[:, :, None] > 0)
    if np.any(need):
        bump = np.ceil(lo / np.where(d_eff[:, :, None] > 0, d_eff[:, :, None] * 15.0, 1.0)).clip(1, 63)
        sc = np.where(need, np.maximum(sc, bump), sc)
    a = np.where(d_eff[:, :, None] > 0, d_safe[:, :, None] * sc, 0.0)
    b = np.where(dmin_eff[:, :, None] > 0, dmin_safe[:, :, None] * mn, 0.0)
    q = np.zeros_like(xb)
    np.divide(xb + b[:, :, :, None], np.where(a > 0, a, 1.0)[:, :, :, None],
              out=q, where=(a > 0)[:, :, :, None])
    q = np.rint(q).clip(0, 15).astype(np.uint8)          # (M,nb,8,32)
    Lg = q.reshape(M, nb, 4, 64)
    qs = (Lg[:, :, :, 0:32] | (Lg[:, :, :, 32:64] << 4)).astype(np.uint8).reshape(M, nb, 128)
    sci = sc.astype(np.uint8); mni = mn.astype(np.uint8)
    aux = np.zeros((M, nb, 12), dtype=np.uint8)
    aux[:, :, 0:4] = sci[:, :, 0:4]
    aux[:, :, 4:8] = mni[:, :, 0:4]
    aux[:, :, 8:12] = (sci[:, :, 4:8] & 15) | ((mni[:, :, 4:8] & 15) << 4)
    aux[:, :, 0:4] |= ((sci[:, :, 4:8] >> 4) << 6)
    aux[:, :, 4:8] |= ((mni[:, :, 4:8] >> 4) << 6)
    hdr = np.empty((M, nb, 4), dtype=np.uint8)
    hdr[:, :, 0:2] = np.frombuffer(d_eff.astype("<f2").tobytes(), dtype=np.uint8).reshape(M, nb, 2)
    hdr[:, :, 2:4] = np.frombuffer(dmin_eff.astype("<f2").tobytes(), dtype=np.uint8).reshape(M, nb, 2)
    return np.concatenate([hdr, aux, qs], axis=2).tobytes()  # (M,nb,144)


def main():
    ap = argparse.ArgumentParser(description="Export GGUF Q4_K_M -> .asmbin v3 (packed Q4_K/Q6_K)")
    ap.add_argument("--gguf", default="models/gguf/Qwen3-0.6B-Q4_K_M.gguf")
    ap.add_argument("--out", default="models/qwen3-0.6b-q4k.asmbin")
    ap.add_argument("--tokenizer-json", default="models/qwen3-0.6b-bf16/tokenizer.json")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--allow-mixed", action="store_true",
                    help="Emit even if per-layer tags are not homogeneous "
                         "(engine will reject at load; offline tooling only)")
    ap.add_argument("--requantize-q4k", action="store_true",
                    help="Requantize Q6_K tensors to Q4_K (dequant via "
                         "gguf_import, requant via quantize_q4k_rows) and emit "
                         "a homogeneous all-Q4_K v3 file the loader accepts. "
                         "Required for Qwen3-0.6B-Q4_K_M (mixed Q4_K/Q6_K).")
    ap.add_argument("--verbatim", action="store_true",
                    help="Pack GGUF blocks byte-for-byte (no requantization). "
                         "Fails for non-homogeneous inputs unless --allow-mixed.")
    args = ap.parse_args()

    t0 = time.time()
    g = GGUF(args.gguf)

    # Arch prefix: qwen3.* (Qwen3) vs llama.* (Llama-arch, e.g. SmolLM2).
    # Llama GGUFs carry explicit key_length (head_dim); fall back to dim//n_heads.
    _p = "qwen3" if "qwen3.embedding_length" in g.kv else "llama"
    dim = int(g.kv[f"{_p}.embedding_length"])
    hidden_dim = int(g.kv[f"{_p}.feed_forward_length"])
    n_layers = int(g.kv[f"{_p}.block_count"])
    n_heads = int(g.kv[f"{_p}.attention.head_count"])
    n_kv_heads = int(g.kv[f"{_p}.attention.head_count_kv"])
    head_dim = int(g.kv[f"{_p}.attention.key_length"]) if f"{_p}.attention.key_length" in g.kv else dim // n_heads
    context = int(g.kv.get(f"{_p}.context_length", 40960))
    rms_eps = float(g.kv[f"{_p}.attention.layer_norm_rms_epsilon"])
    rope_theta = float(g.kv[f"{_p}.rope.freq_base"])
    # Tensor-probe QK-Norm (SmolLM2/Llama-arch GGUFs have no attn_q/k_norm).
    _gqk0 = "blk.0.attn_q_norm.weight" in g.tensors
    _gqk1 = "blk.0.attn_k_norm.weight" in g.tensors
    assert _gqk0 == _gqk1, f"layer0 q/k norm presence disagree: q={_gqk0} k={_gqk1}"
    has_qk_norm = _gqk0
    print(f"arch prefix={_p}, QK-Norm: {'present' if has_qk_norm else 'absent'} (tensor-probe)")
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
        if tname in TYPE_TO_TAG:
            return TYPE_TO_TAG[tname]
        raise ValueError(f"{name}: type {tname} not Q4_K/Q6_K/Q5_K/Q2_K/Q3_K (v3 packed-only)")

    emb_tag = tag_of("token_embd.weight")
    # WS2 tags 4/5/6 do not fit the frozen 2-bit layer fields: homogeneous WS2
    # files carry the tag only in the embed byte and write layer words 0x0000
    # (loader treats field 0 as "use embed tag"). Tags 2/3 keep 2-bit fields.
    ws2_mode = emb_tag >= 4
    layer_words = []
    homogeneous = True
    for l in range(n_layers):
        word = 0
        for i, (suffix, _shape) in enumerate(LAYER_MATS):
            t = tag_of(f"blk.{l}.{suffix}.weight")
            if t != emb_tag:
                homogeneous = False
            if not ws2_mode:
                word |= t << (2 * i)
        layer_words.append(word)

    TAG_NAME = {2: "Q4_K", 3: "Q6_K", 4: "Q5_K", 5: "Q2_K", 6: "Q3_K"}
    print(f"embed tag={emb_tag} ({TAG_NAME.get(emb_tag, '?')}), "
          f"homogeneous={homogeneous}, ws2={ws2_mode}")
    for l in range(n_layers):
        tags = [(layer_words[l] >> (2 * i)) & 3 for i in range(7)]
        print(f"  layer {l}: tags={tags} word=0x{layer_words[l]:04x}")
    requantize = args.requantize_q4k and not args.verbatim
    if requantize:
        # Every matrix (embed + 7/layer) becomes Q4_K -> homogeneous word.
        emb_tag_eff = TAG_Q4K
        layer_words_eff = [0x2AAA] * n_layers  # 7 tags of 2 (0b10) per word
        print(f"REQUIANTIZE mode: Q6_K tensors dequantized via gguf_import and "
              f"requantized to Q4_K; emitting homogeneous all-Q4_K v3 "
              f"(embed tag {emb_tag_eff}, layer words 0x2aaa).")
    else:
        emb_tag_eff = emb_tag
        layer_words_eff = layer_words
        if not homogeneous and not args.allow_mixed:
            print("\nERROR: per-layer tags are NOT homogeneous; v3 engine requires one "
                  "block size for all layers (fixed-stride walk). Qwen3-0.6B-Q4_K_M "
                  "mixes Q4_K/Q6_K per layer. Re-run with --requantize-q4k to emit a "
                  "homogeneous all-Q4_K artifact, --allow-mixed for a tooling-only "
                  "file, or supply a homogeneous GGUF.")
            sys.exit(2)

    for name in ("output_norm.weight",):
        tname, dims, _ = tensor_raw_bytes(g, name)
        assert tname == "F32" and dims == [dim], (name, tname, dims)
    for l in range(n_layers):
        _norm_specs = [("attn_norm", [dim]), ("ffn_norm", [dim])]
        if has_qk_norm:
            _norm_specs += [("attn_q_norm", [head_dim]), ("attn_k_norm", [head_dim])]
        for suffix, nd in _norm_specs:
            tname, dims, _ = tensor_raw_bytes(g, f"blk.{l}.{suffix}.weight")
            assert tname == "F32" and dims == nd, (f"blk.{l}.{suffix}", tname, dims)

    # WS5 specials/EOS from GGUF kv (tokens index + eos/pad ids); fail loud.
    specials = ew.resolve_specials_gguf(g.kv, vocab_size)
    print(f"Specials: {specials}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tok_blob = ew.build_tokenizer_blob(args.tokenizer_json, vocab_size)

    with open(args.out, "wb") as out:
        out.write(b"\x00" * HEADER_SIZE)

        off_tokenizer = pad64(out)
        out.write(tok_blob)

        off_embed = pad64(out)
        copy_tensor_maybe_requant(out, g, "token_embd.weight", requantize)

        off_layers = pad64(out)
        layer_stride = 0
        for l in range(n_layers):
            layer_start = pad64(out)
            p = f"blk.{l}"
            copy_tensor(out, g, f"{p}.attn_norm.weight", out)
            if has_qk_norm:
                copy_tensor(out, g, f"{p}.attn_q_norm.weight", out)
                copy_tensor(out, g, f"{p}.attn_k_norm.weight", out)
            copy_tensor(out, g, f"{p}.ffn_norm.weight", out)
            for suffix, _shape in LAYER_MATS:
                pad64(out)
                copy_tensor_maybe_requant(out, g, f"{p}.{suffix}.weight", requantize)
            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if l == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride or args.allow_mixed, \
                    f"Layer {l} stride {this_stride} != {layer_stride} (non-homogeneous? use --requantize-q4k/--allow-mixed)"
            if (l + 1) % 7 == 0 or l == n_layers - 1:
                print(f"  Exported layer {l + 1}/{n_layers} (stride={layer_stride:,} B)")

        off_final_norm = pad64(out)
        copy_tensor(out, g, "output_norm.weight", out)

        # Kind table at tail: [embed tag][layer0 word]...[layerN-1 word]
        off_kinds = pad64(out)
        kinds = bytes([emb_tag_eff]) + b"".join(struct.pack("<H", w) for w in layer_words_eff)
        out.write(kinds)
        file_size = pad64(out)

        flags = FLAG_TIED_EMB | (FLAG_QK_NORM if has_qk_norm else 0) | FLAG_KQUANT | FLAG_SPECIALS
        eos_1, eos_2 = specials["eos_1"], specials["eos_2"]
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
        header = header + ew.pack_header_ext(specials)
        assert len(header) == HEADER_SIZE
        # patch kind-table offset into bytes 112..119
        header = header[:112] + struct.pack("<Q", off_kinds) + header[120:]
        out.seek(0)
        out.write(header)

    dt = time.time() - t0
    print(f"\nExport complete: {args.out}")
    print(f"  Format       : .asmbin v3 (flags=0x{flags:x} KQUANT, homogeneous={homogeneous}, requantize_q4k={requantize})")
    print(f"  GGUF source  : {args.gguf} ({'Q4_K verbatim + Q6_K dequant->requant Q4_K' if requantize else 'packed bytes copied verbatim'})")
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
