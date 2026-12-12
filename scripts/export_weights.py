#!/usr/bin/env python3
"""
Export Qwen3-0.6B (BF16 safetensors + tokenizer.json) into a compact,
64-byte aligned, directly mmap-able .asmbin file for pure x86-64 asm-llm.

Weight format: Per-row split Q8_0 (block size = 32, symmetric int8 in [-127, 127]):
  Each row of K elements (K multiple of 32) is stored as:
    - v2 (--scale-dtype fp16, default): [K int8 weights][K/32 * 2B fp16 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1088, 2176, 3264} B.
    - v1 (--scale-dtype fp32):          [K int8 weights][K/32 * 4B fp32 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1152, 2304, 3456} B.
  Every row stride is an exact multiple of 64 bytes, ensuring 32-byte aligned AVX2 loads.
"""

import argparse
import json
import os
import struct
import time
import numpy as np

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_SPECIALS = 16
HEADER_SIZE = 256  # WS5: 128B base + bytes 128..155 specials ext, 156..255 zero
TOK_ABSENT = 0xFFFFFFFF
NL_PIECE = "\u010a"   # GPT-2 byte-unicode for '\n' (token text)
NL2_PIECE = "\u010a\u010a"  # GPT-2 byte-unicode for '\n\n'
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots for 151,387 merges (load factor ~0.289)
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def load_safetensors_header(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    data_offset = 8 + hdr_len
    return hdr, data_offset


def read_tensor_f32(f, hdr, data_offset: int, name: str) -> np.ndarray:
    meta = hdr[name]
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    start, end = meta["data_offsets"]
    f.seek(data_offset + start)
    raw = f.read(end - start)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.reshape(shape)
    elif dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    elif dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    else:
        raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str = "fp16") -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)  # [M, K] int8
    # Pack each row contiguously: [K int8][nb*scale_bytes_per_block scale bytes]
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return row_packed.tobytes()


def build_tokenizer_blob(tok_json_path: str, vocab_size: int) -> bytes:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # 1. byte_to_tok[256]
    # Some vocabs (e.g. SmolLM2-360M) omit single-byte tokens for bytes that
    # never occur in training text (invalid standalone UTF-8: 0xC0/0xC1/
    # 0xF5-0xFF and unused controls). The runtime table needs all 256 slots;
    # map missing bytes to the vocab's <|endoftext|> id (0 for SmolLM2), which
    # is unreachable from valid UTF-8 prompts. Fail loud if it is absent too.
    _fallback = vocab.get("<|endoftext|>", 0)
    _missing = [b for b in range(256) if b2u[b] not in vocab]
    if _missing:
        assert _fallback in vocab.values(), "byte_to_tok fallback <|endoftext|> not in vocab"
        print(f"Tokenizer: {len(_missing)} byte(s) without a vocab token "
              f"({[hex(b) for b in _missing]}); mapping to id {_fallback}")
    byte_to_tok = np.array([vocab.get(b2u[b], _fallback) for b in range(256)], dtype=np.uint32)

    # 2. Raw decoded UTF-8 byte string for every token ID 0..vocab_size-1
    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # 3. Pre-built Fibonacci-hashed open-addressing merge table
    # Entry layout (16 bytes): <Q key, <I merged_id, <I rank (0xFFFFFFFF = empty)
    ht_keys = np.zeros(HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ")
        ia = vocab[a]
        ib = vocab[b]
        ic = vocab[a + b]
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    print(
        f"Tokenizer: {len(merges)} merges in {HT_SIZE} slots "
        f"(load={len(merges)/HT_SIZE:.3f}, avg_probe={total_probes/len(merges):.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    # Pack structured array for merge table
    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    # Lay out sub-sections inside tokenizer blob (all 64-byte aligned relative to blob start)
    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


def resolve_specials(model_dir: str, vocab_size: int):
    """Resolve per-model chat specials + EOS (WS5).

    Priority: tokenizer.json added_tokens -> tokenizer_config.json
    (eos/bos strings + added_tokens_decoder) -> generation_config.json
    (eos_token_id int/list) -> GGUF-style kv is handled in export_gguf.py
    (resolve_specials_gguf). NL/NL2 come from the tokenizer.json vocab
    pieces. Returns dict with im_start/im_end/think_start/think_end/nl/nl2
    (TOK_ABSENT when absent) and eos_1/eos_2. Fails loud (ValueError) when
    im_start/im_end/nl cannot be resolved or validation fails -- never
    silently keeps the old Qwen3 defaults for a non-Qwen vocab. A legacy
    Qwen3 override is available via --specials=qwen3 in main().
    """
    content_to_id = {}
    vocab = {}
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        with open(tok_path, "r", encoding="utf-8") as f:
            tj = json.load(f)
        vocab = tj.get("model", {}).get("vocab", {}) or {}
        for at in tj.get("added_tokens", []) or []:
            if isinstance(at, dict) and "content" in at and "id" in at:
                content_to_id[str(at["content"])] = int(at["id"])
    tok_cfg = {}
    tc_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.exists(tc_path):
        with open(tc_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)
        for kid, v in (tok_cfg.get("added_tokens_decoder", {}) or {}).items():
            if isinstance(v, dict) and "content" in v:
                try:
                    content_to_id.setdefault(str(v["content"]), int(kid))
                except (TypeError, ValueError):
                    continue
    def from_added(name):
        return content_to_id.get(name)

    gen_eos = None
    gc_path = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(gc_path):
        with open(gc_path, "r", encoding="utf-8") as f:
            gen = json.load(f)
        gen_eos = gen.get("eos_token_id")
    if isinstance(gen_eos, (list, tuple)):
        gen_list = [int(x) for x in gen_eos]
    elif gen_eos is None:
        gen_list = []
    else:
        gen_list = [int(gen_eos)]

    def eos_of_cfg(key):
        v = tok_cfg.get(key)
        if isinstance(v, str) and v in content_to_id:
            return content_to_id[v]
        if isinstance(v, str) and v in vocab:
            return int(vocab[v])
        return None

    im_start = from_added("<|im_start|>")
    im_end = from_added("<|im_end|>")
    think_start = from_added("<think>")
    think_end = from_added("</think>")
    endoftext = from_added("<|endoftext|>")
    if endoftext is None:
        endoftext = eos_of_cfg("eos_token")
    nl = vocab.get(NL_PIECE)
    nl2 = vocab.get(NL2_PIECE)
    if im_start is None or im_end is None or nl is None:
        raise ValueError(
            "specials: cannot resolve im_start/im_end/nl from "
            f"{model_dir} (tokenizer.json added_tokens={len(content_to_id)}, "
            f"vocab nl={'yes' if nl is not None else 'no'}); refusing to "
            "export with hardcoded Qwen3 ids (see --specials=qwen3 legacy override)")
    eos_1 = gen_list[0] if gen_list else (im_end if im_end is not None else eos_of_cfg("eos_token"))
    eos_2 = gen_list[1] if len(gen_list) > 1 else (endoftext if endoftext is not None else eos_1)
    sp = {
        "im_start": int(im_start), "im_end": int(im_end),
        "think_start": TOK_ABSENT if think_start is None else int(think_start),
        "think_end": TOK_ABSENT if think_end is None else int(think_end),
        "nl": int(nl), "nl2": TOK_ABSENT if nl2 is None else int(nl2),
        "eos_1": int(eos_1), "eos_2": int(eos_2),
    }
    validate_specials(sp, vocab_size)
    return sp


def validate_specials(sp: dict, vocab_size: int):
    """Fail-loud validation shared by both exporters (WS5)."""
    def present(v):
        return v != TOK_ABSENT
    for k in ("im_start", "im_end", "nl", "eos_1", "eos_2"):
        v = sp[k]
        assert present(v) and 0 <= v < vocab_size, f"specials: {k}={v} not in [0,{vocab_size})"
    for k in ("think_start", "think_end", "nl2"):
        v = sp[k]
        assert (not present(v)) or (0 <= v < vocab_size), f"specials: {k}={v} out of vocab range"
    assert sp["im_start"] != sp["im_end"], "specials: im_start == im_end"
    assert present(sp["think_start"]) == present(sp["think_end"]), \
        "specials: think_start/think_end must be both present or both absent"


def pack_header_ext(sp: dict) -> bytes:
    """128..255 block: six ids + flags(0) + zero reserved (128 bytes)."""
    ext = struct.pack("<6I", sp["im_start"], sp["im_end"], sp["think_start"],
                      sp["think_end"], sp["nl"], sp["nl2"]) + struct.pack("<I", 0)
    assert len(ext) == 28
    return ext + b"\x00" * (256 - 128 - len(ext))


def resolve_specials_gguf(kv: dict, vocab_size: int):
    """GGUF path (WS5): token strings index + eos/bos/pad/unk kv ids."""
    toks = kv.get("tokenizer.ggml.tokens") or []

    def idx(s):
        try:
            return toks.index(s)
        except ValueError:
            return None

    eos_kv = kv.get("tokenizer.ggml.eos_token_id")
    pad_kv = kv.get("tokenizer.ggml.padding_token_id")
    im_start, im_end = idx("<|im_start|>"), idx("<|im_end|>")
    endoftext = idx("<|endoftext|>")
    nl, nl2 = idx(NL_PIECE), idx(NL2_PIECE)
    if im_start is None or im_end is None or nl is None:
        raise ValueError(
            "specials(GGUF): cannot resolve im_start/im_end/nl from "
            f"tokenizer.ggml.tokens ({len(toks)} tokens); refusing hardcoded defaults")
    eos_1 = int(eos_kv) if eos_kv is not None else int(im_end)
    eos_2 = int(endoftext) if endoftext is not None else (int(pad_kv) if pad_kv is not None else eos_1)
    sp = {
        "im_start": int(im_start), "im_end": int(im_end),
        "think_start": TOK_ABSENT if idx("<think>") is None else int(idx("<think>")),
        "think_end": TOK_ABSENT if idx("</think>") is None else int(idx("</think>")),
        "nl": int(nl), "nl2": TOK_ABSENT if nl2 is None else int(nl2),
        "eos_1": eos_1, "eos_2": eos_2,
    }
    validate_specials(sp, vocab_size)
    return sp


def export_model(model_dir: str, out_path: str, max_seq_len: int = 4096, scale_dtype: str = "fp16", specials_override=None):
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"
    version = VERSION_V2 if use_fp16 else VERSION_V1
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    if "head_dim" in cfg:
        head_dim = int(cfg["head_dim"])
    else:  # Llama/Qwen2 omit head_dim: derive hidden_size / num_attention_heads
        assert dim % n_heads == 0, f"hidden_size {dim} not divisible by num_attention_heads {n_heads}"
        head_dim = dim // n_heads
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    if specials_override == "qwen3":
        specials = {"im_start": 151644, "im_end": 151645, "think_start": 151667,
                    "think_end": 151668, "nl": 198, "nl2": 271,
                    "eos_1": 151645, "eos_2": 151643}
        validate_specials(specials, vocab_size)
    else:
        specials = resolve_specials(model_dir, vocab_size)
    print(f"Specials: {specials}")

    st_path = os.path.join(model_dir, "model.safetensors")
    tok_path = os.path.join(model_dir, "tokenizer.json")
    hdr, data_offset = load_safetensors_header(st_path)

    # Tensor-probe QK-Norm presence (ground truth; hdr is already loaded).
    _qk0 = "model.layers.0.self_attn.q_norm.weight" in hdr
    _qk1 = "model.layers.0.self_attn.k_norm.weight" in hdr
    assert _qk0 == _qk1, f"layer0 q/k norm presence disagree: q={_qk0} k={_qk1}"
    has_qk_norm = _qk0
    if has_qk_norm and n_layers > 1:
        assert f"model.layers.{n_layers - 1}.self_attn.q_norm.weight" in hdr, "last layer q_norm missing (non-uniform QK-Norm)"
        assert f"model.layers.{n_layers - 1}.self_attn.k_norm.weight" in hdr, "last layer k_norm missing (non-uniform QK-Norm)"
    print(f"QK-Norm: {'present' if has_qk_norm else 'absent'} (tensor-probe on layer 0)")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tok_blob = build_tokenizer_blob(tok_path, vocab_size)

    with open(st_path, "rb") as sf, open(out_path, "wb") as out:
        # Reserve header
        out.write(b"\x00" * HEADER_SIZE)

        # 1. Tokenizer section
        off_tokenizer = pad64(out)
        out.write(tok_blob)

        # 2. Embeddings (tied with lm_head)
        off_embed = pad64(out)
        emb = read_tensor_f32(sf, hdr, data_offset, "model.embed_tokens.weight")
        assert emb.shape == (vocab_size, dim), f"Unexpected embed shape {emb.shape}"
        if "lm_head.weight" in hdr and tie_emb:
            lmh = read_tensor_f32(sf, hdr, data_offset, "lm_head.weight")
            max_diff = float(np.max(np.abs(emb - lmh)))
            assert max_diff == 0.0, f"tie_word_embeddings=True but diff={max_diff}"
            print("Verified embed_tokens == lm_head exact (max_diff=0.0)")
            del lmh
        print(f"Quantizing embed_tokens {emb.shape} -> Q8_0 (scale_dtype={scale_dtype}, v{version})...")
        out.write(quantize_matrix_q8_0_row_split(emb, scale_dtype=scale_dtype))
        del emb

        # 3. Transformer layers (fixed 64-byte aligned stride)
        off_layers = pad64(out)
        layer_stride = 0
        for l in range(n_layers):
            layer_start = pad64(out)
            prefix = f"model.layers.{l}"

            # FP32 norm vectors (q/k only when the checkpoint has QK-Norm)
            in_norm = read_tensor_f32(sf, hdr, data_offset, f"{prefix}.input_layernorm.weight")
            post_norm = read_tensor_f32(sf, hdr, data_offset, f"{prefix}.post_attention_layernorm.weight")
            assert in_norm.shape == (dim,)
            assert post_norm.shape == (dim,)
            out.write(in_norm.astype("<f4").tobytes())
            if has_qk_norm:
                q_norm = read_tensor_f32(sf, hdr, data_offset, f"{prefix}.self_attn.q_norm.weight")
                k_norm = read_tensor_f32(sf, hdr, data_offset, f"{prefix}.self_attn.k_norm.weight")
                assert q_norm.shape == (head_dim,)
                assert k_norm.shape == (head_dim,)
                out.write(q_norm.astype("<f4").tobytes())
                out.write(k_norm.astype("<f4").tobytes())
            out.write(post_norm.astype("<f4").tobytes())

            # 7 Q8_0 projection matrices in fixed order
            proj_specs = [
                (f"{prefix}.self_attn.q_proj.weight", (n_heads * head_dim, dim)),
                (f"{prefix}.self_attn.k_proj.weight", (n_kv_heads * head_dim, dim)),
                (f"{prefix}.self_attn.v_proj.weight", (n_kv_heads * head_dim, dim)),
                (f"{prefix}.self_attn.o_proj.weight", (dim, n_heads * head_dim)),
                (f"{prefix}.mlp.gate_proj.weight", (hidden_dim, dim)),
                (f"{prefix}.mlp.up_proj.weight", (hidden_dim, dim)),
                (f"{prefix}.mlp.down_proj.weight", (dim, hidden_dim)),
            ]
            for name, expected_shape in proj_specs:
                pad64(out)
                mat = read_tensor_f32(sf, hdr, data_offset, name)
                assert mat.shape == expected_shape, f"{name}: got {mat.shape}, expected {expected_shape}"
                out.write(quantize_matrix_q8_0_row_split(mat, scale_dtype=scale_dtype))

            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if l == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride, f"Layer {l} stride {this_stride} != {layer_stride}"

            if (l + 1) % 7 == 0 or l == n_layers - 1:
                print(f"  Exported layer {l + 1}/{n_layers} (stride={layer_stride:,} B)")

        # 4. Final RMSNorm
        off_final_norm = pad64(out)
        final_norm = read_tensor_f32(sf, hdr, data_offset, "model.norm.weight")
        assert final_norm.shape == (dim,)
        out.write(final_norm.astype("<f4").tobytes())
        file_size = pad64(out)

        # Write 256-byte header (128B base + WS5 specials extension).
        # QK-Norm flag is tensor-probed (WS4): Llama-arch checkpoints without
        # q/k norms (e.g. SmolLM2) clear FLAG_QK_NORM; specials resolver
        # (WS5) supplies the per-model ids/eos regardless.
        flags = (FLAG_TIED_EMB if tie_emb else 0) | (FLAG_QK_NORM if has_qk_norm else 0) | (FLAG_FP16_SCALES if use_fp16 else 0) | FLAG_SPECIALS
        eos_1 = specials["eos_1"]
        eos_2 = specials["eos_2"]
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQ16s",
            MAGIC,
            version,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_norm_eps,
            rope_theta,
            eos_1,
            eos_2,
            HT_MASK,
            flags,
            off_tokenizer,
            off_embed,
            off_layers,
            layer_stride,
            off_final_norm,
            file_size,
            b"\x00" * 16,
        ) + pack_header_ext(specials)
        assert len(header) == HEADER_SIZE
        out.seek(0)
        out.write(header)

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{version} (scale_dtype={scale_dtype}, flags=0x{flags:x}, qk_norm={'present' if (flags & FLAG_QK_NORM) else 'absent'})")
    print(f"  Total size   : {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Export Qwen3-0.6B safetensors to .asmbin Q8_0")
    ap.add_argument("--model-dir", default="models/qwen3-0.6b-bf16", help="Directory containing Qwen3-0.6B config.json, model.safetensors, tokenizer.json")
    ap.add_argument("--out", default="models/qwen3-0.6b-q8_0.asmbin", help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--scale-dtype", choices=["fp16", "fp32"], default="fp16", help="Per-block Q8_0 scale dtype (fp16 -> v2 compact, fp32 -> v1 legacy)")
    ap.add_argument("--specials", choices=["qwen3"], default=None, help="Legacy override: force Qwen3 specials/EOS instead of resolving per-model (default: resolve from tokenizer files, fail loud)")
    args = ap.parse_args()
    export_model(args.model_dir, args.out, args.max_seq_len, scale_dtype=args.scale_dtype, specials_override=args.specials)


if __name__ == "__main__":
    main()
