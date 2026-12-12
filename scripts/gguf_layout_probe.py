#!/usr/bin/env python3
"""WS6 probe: resolve the .asmbin 11-pointer layer recipe against GGUF tensors.

Reuses scripts/gguf_import.GGUF by import (no parser duplication).
For each GGUF file (default: main-tree Qwen3-0.6B Q4_K_M + Q8_0, read-only):

  * resolves the 11 pointers computed by transformer.asm .layer_lp
    (in_norm, q_norm, k_norm, post_norm, q, k, v, o, gate, up, down)
    to GGUF tensor names + offsets + types for layer 0 and layer N-1;
  * stride-checks ALL layers: actual per-layer span (max end - min off),
    recipe-model span (homogeneous packed walk mirroring .layer_lp),
    tiling/overlap/bounds, per-tensor native row strides;
  * flags mismatches a direct-GGUF loader would have to handle:
    mixed per-layer tags, non-uniform layer spans, recipe-order vs
    writer-order offsets, fused-QKV / gate-up contiguity breaks,
    non-F32 norms, alignment, unknown/unverifiable tensor types;
  * times header parse (GGUF() construction, median of 3) — header-parse
    latency only; this probe runs NO inference.

Exit code: 0 = no hard errors (soft flags may exist), 1 = hard errors
(missing tensor, wrong dims, overlap, out-of-bounds, bad file),
2 = usage/IO error. Soft flags are listed under FLAGS, never hidden.

Usage:
  python3 scripts/gguf_layout_probe.py [--gguf PATH ...] [--json OUT.json]
Defaults resolve to the main-tree models/gguf/ copies (read-only) so the
probe can run from any worktree; --gguf overrides.
"""
import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_import import GGUF, TYPE_NAME  # noqa: E402  (reuse, do not re-implement)

MAIN_TREE = "/home/jon/code/withcursor/llm.asm"
DEFAULT_GGUFS = [
    f"{MAIN_TREE}/models/gguf/Qwen3-0.6B-Q4_K_M.gguf",
    f"{MAIN_TREE}/models/gguf/Qwen3-0.6B-Q8_0.gguf",
]

# GGUF._tensor_bytes handles exactly these (anything else falls back to
# len(dims)*8, which is a guess -- treated here as UNVERIFIABLE).
KNOWN_TYPES = {"F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q2_K", "Q3_K"}
# v3 packed block bytes per 256 elems (export_gguf.py BLK_BYTES; engine tags 2/3)
PACKED_BLK = {"Q4_K": 144, "Q6_K": 210}
V3_TAG = {"Q4_K": 2, "Q6_K": 3}
# 11-pointer recipe order (transformer.asm .layer_lp, rsp+24..104).
# expected ggml dims are [K(in), M(out)] (ne[0] fastest); norms are 1-D.
RECIPE = [
    # slot,       gguf suffix,    expected dims fn(dims dict)->list
    ("in_norm",   "attn_norm",    lambda d: [d["dim"]]),
    ("q_norm",    "attn_q_norm",  lambda d: [d["head_dim"]]),
    ("k_norm",    "attn_k_norm",  lambda d: [d["head_dim"]]),
    ("post_norm", "ffn_norm",     lambda d: [d["dim"]]),
    ("q",         "attn_q",       lambda d: [d["dim"], d["q_dim"]]),
    ("k",         "attn_k",       lambda d: [d["dim"], d["kv_dim"]]),
    ("v",         "attn_v",       lambda d: [d["dim"], d["kv_dim"]]),
    ("o",         "attn_output",  lambda d: [d["q_dim"], d["dim"]]),
    ("gate",      "ffn_gate",     lambda d: [d["dim"], d["hidden"]]),
    ("up",        "ffn_up",       lambda d: [d["dim"], d["hidden"]]),
    ("down",      "ffn_down",     lambda d: [d["hidden"], d["dim"]]),
]
MAT_SLOTS = ["q", "k", "v", "o", "gate", "up", "down"]  # kind-table order


def align64(n):
    return (n + 63) & ~63


def tname(typ):
    return TYPE_NAME.get(typ, f"UNKNOWN({typ})")


def tensor_info(g, name):
    """(dims, type_name, rel_off, abs_off, nbytes|None) for one GGUF tensor."""
    dims, typ, off = g.tensors[name]
    tn = tname(typ)
    total = 1
    for x in dims:
        total *= x
    nbytes = GGUF._tensor_bytes(dims, typ, total) if tn in KNOWN_TYPES else None
    return dims, tn, off, g.data_start + off, nbytes


def recipe_model(dims, blk_bytes):
    """Mirror .layer_lp pointer walk (v3 homogeneous packed model).

    Norms are contiguous F32 (no padding between them in the walk);
    ALIGN64 before each matrix; row stride = K/256 * blk_bytes.
    Returns (rel_offsets dict slot->int, span incl trailing align64).
    """
    rel = {}
    cur = 0
    rel["in_norm"] = cur;    cur += dims["dim"] * 4
    rel["q_norm"] = cur;     cur += dims["head_dim"] * 4
    rel["k_norm"] = cur;     cur += dims["head_dim"] * 4
    rel["post_norm"] = cur;  cur += dims["dim"] * 4
    spec = [("q", dims["q_dim"], dims["dim"]), ("k", dims["kv_dim"], dims["dim"]),
            ("v", dims["kv_dim"], dims["dim"]), ("o", dims["dim"], dims["q_dim"]),
            ("gate", dims["hidden"], dims["dim"]), ("up", dims["hidden"], dims["dim"]),
            ("down", dims["dim"], dims["hidden"])]
    for slot, m, k in spec:
        cur = align64(cur)
        rel[slot] = cur
        cur += m * (k // 256 * blk_bytes)
    return rel, align64(cur)


def probe(path):
    out = {"path": path, "flags": [], "hard_errors": []}
    flags, hard = out["flags"], out["hard_errors"]

    def flag(msg):
        if msg not in flags:
            flags.append(msg)

    fsize = os.path.getsize(path)
    out["file_size"] = fsize

    # --- header-parse latency (median of 3 constructions; process-warm) ---
    times = []
    g = None
    for _ in range(3):
        t0 = time.perf_counter()
        g = GGUF(path)
        times.append((time.perf_counter() - t0) * 1000.0)
    out["parse_ms_median"] = round(statistics.median(times), 2)
    out["parse_ms_runs"] = [round(t, 2) for t in times]
    out["gguf_version"] = g.version
    out["data_start"] = g.data_start
    out["header_bytes"] = g.data_start  # everything before tensor data
    out["n_kv"] = len(g.kv)
    out["n_tensors"] = len(g.tensors)
    out["type_counter"] = dict(Counter(tname(t) for _, t, _ in g.tensors.values()))
    align_kv = g.kv.get("general.alignment")
    out["kv_alignment"] = align_kv if align_kv is not None else "(absent -> GGUF default 32)"
    if g.data_start % 32:
        flag(f"data_start {g.data_start} is not 32B-aligned")
    tok = g.kv.get("tokenizer.ggml.tokens") or []
    mer = g.kv.get("tokenizer.ggml.merges") or []
    out["tokenizer_kv"] = {"tokens": len(tok), "merges": len(mer),
                           "eos_token_id": g.kv.get("tokenizer.ggml.eos_token_id"),
                           "token_bytes_est": sum(len(s.encode()) for s in tok if isinstance(s, str))}

    # --- dims from kv (fail soft: record and bail to summary) ---
    try:
        dm = {
            "dim": int(g.kv["qwen3.embedding_length"]),
            "hidden": int(g.kv["qwen3.feed_forward_length"]),
            "n_layers": int(g.kv["qwen3.block_count"]),
            "n_heads": int(g.kv["qwen3.attention.head_count"]),
            "n_kv_heads": int(g.kv["qwen3.attention.head_count_kv"]),
            "head_dim": int(g.kv["qwen3.attention.key_length"]),
        }
    except (KeyError, TypeError, ValueError) as e:
        hard.append(f"missing/invalid qwen3 dims in kv: {e}")
        out["dims"] = dm if 'dm' in dir() else {}
        return out
    dm["q_dim"] = dm["n_heads"] * dm["head_dim"]
    dm["kv_dim"] = dm["n_kv_heads"] * dm["head_dim"]
    out["dims"] = dm
    out["arch"] = g.kv.get("general.architecture")

    # --- global tensor sanity: bounds, overlap, unverifiable types ---
    entries = []
    for name in g.tensors:
        dims, tn, off, absoff, nb = tensor_info(g, name)
        entries.append((off, name, dims, tn, nb))
        if nb is None:
            flag(f"UNVERIFIABLE type {tn} for {name} (GGUF._tensor_bytes fallback; "
                 "direct loader cannot bound-check this tensor)")
        elif absoff + nb > fsize:
            hard.append(f"{name} ends at {absoff + nb} beyond file size {fsize}")
    entries.sort()
    for (o1, n1, _d1, _t1, nb1), (o2, n2, _d2, _t2, _nb2) in zip(entries, entries[1:]):
        if nb1 is not None and o1 + nb1 > o2:
            hard.append(f"overlap: {n1} ends {o1 + nb1} after {n2} starts {o2}")
    mats_abs64 = sum(1 for name, (_d, _t, o) in g.tensors.items()
                     if any(name.endswith("." + s + ".weight") for s, _ in
                            [(suf, None) for _slot, suf, _f in RECIPE if _slot in MAT_SLOTS])
                     and (g.data_start + o) % 64 == 0)
    out["matrix_tensors_64B_aligned"] = mats_abs64

    # --- tied embed / lm_head resolution ---
    glob = {}
    for gname, want in [("token_embd.weight", [dm["dim"], None]),
                        ("output_norm.weight", [dm["dim"]])]:
        if gname not in g.tensors:
            hard.append(f"missing global tensor {gname}")
            continue
        dims, tn, off, absoff, nb = tensor_info(g, gname)
        glob[gname] = {"dims": dims, "type": tn, "rel_off": off, "abs_off": absoff, "bytes": nb}
        if gname == "output_norm.weight" and tn != "F32":
            hard.append(f"output_norm.weight is {tn}, engine rmsnorm reads raw F32")
    if "token_embd.weight" in g.tensors:
        edims = g.tensors["token_embd.weight"][0]
        if len(edims) != 2 or edims[0] != dm["dim"]:
            hard.append(f"token_embd.weight dims {edims} != [dim={dm['dim']}, vocab]")
        else:
            out["vocab_size"] = edims[1]
    out["untied_output_weight_present"] = "output.weight" in g.tensors
    if out["untied_output_weight_present"]:
        flag("output.weight present (untied): direct loader needs separate lm_head handling; "
             "current engine assumes tied embed==lm_head")
    out["globals"] = glob

    # --- per-layer resolution + stride check (all layers) ---
    n = dm["n_layers"]
    spans, span_layers, tag_rows = [], {}, []
    qkv_contig = gu_contig = 0
    recipe_mismatch_layers = 0
    layer_tables = {}
    # recipe blk from layer-0 q tag, exactly as engine .stride_v3 does
    q0_type = None
    if f"blk.0.attn_q.weight" in g.tensors:
        q0_type = tname(g.tensors["blk.0.attn_q.weight"][1])
    blk_engine = PACKED_BLK.get(q0_type)
    rel_recipe, recipe_span = ([], None)
    if blk_engine:
        rel_recipe, recipe_span = recipe_model(dm, blk_engine)
    out["recipe_blk_bytes_from_L0q"] = blk_engine
    out["recipe_span_homogeneous"] = recipe_span

    for l in range(n):
        rows = {}
        ok = True
        for slot, suffix, dims_fn in RECIPE:
            name = f"blk.{l}.{suffix}.weight"
            if name not in g.tensors:
                hard.append(f"layer {l}: missing {name}")
                ok = False
                continue
            dims, tn, off, absoff, nb = tensor_info(g, name)
            exp = dims_fn(dm)
            if dims != exp:
                hard.append(f"layer {l} {name}: dims {dims} != expected ggml {exp}")
            if slot in ("in_norm", "q_norm", "k_norm", "post_norm") and tn != "F32":
                hard.append(f"layer {l} {name}: norm type {tn} != F32 (engine reads raw fp32)")
            rows[slot] = {"name": name, "dims": dims, "type": tn,
                          "rel_off": off, "abs_off": absoff, "bytes": nb}
            if slot in MAT_SLOTS and nb is not None and len(dims) == 2:
                if nb % dims[1] != 0:
                    hard.append(f"layer {l} {name}: bytes {nb} not divisible by rows {dims[1]}")
                else:
                    rows[slot]["row_bytes_native"] = nb // dims[1]
        if not ok or len(rows) < 11:
            continue
        lo = min(r["rel_off"] for r in rows.values())
        hi = max(r["rel_off"] + (r["bytes"] or 0) for r in rows.values())
        span = hi - lo
        spans.append(span)
        span_layers.setdefault(span, []).append(l)
        for r in rows.values():
            r["rel_to_layer"] = r["rel_off"] - lo
        tags = tuple(rows[s]["type"] for s in MAT_SLOTS)
        tag_rows.append((l, tags))

        def end_of(slot):
            r = rows[slot]
            return None if r["bytes"] is None else r["rel_off"] + r["bytes"]

        if end_of("q") == rows["k"]["rel_off"] and end_of("k") == rows["v"]["rel_off"]:
            qkv_contig += 1
        if end_of("gate") == rows["up"]["rel_off"]:
            gu_contig += 1

        # recipe-order check: recipe rel offsets vs actual rel-to-layer
        if rel_recipe:
            mism = [s for s, _suf, _f in RECIPE if rows[s]["rel_to_layer"] != rel_recipe[s]]
            if mism:
                recipe_mismatch_layers += 1
                rows["_recipe_mismatch_slots"] = mism
        if l in (0, n - 1):
            layer_tables[f"layer{l}"] = {s: rows[s] for s, _suf, _f in RECIPE}
            layer_tables[f"layer{l}"]["_span"] = span
            layer_tables[f"layer{l}"]["_tags_qkvo_gud"] = list(tags)

    out["layers"] = layer_tables
    out["span_distinct"] = {str(k): v for k, v in sorted(span_layers.items())}
    out["span_uniform"] = len(span_layers) == 1
    if not out["span_uniform"]:
        flag(f"non-uniform actual layer spans {sorted(span_layers)}: "
             f"fixed-stride walk (CTX_LAYER_STRIDE) cannot address GGUF layers; "
             f"a per-layer pointer table is required")
    out["qkv_contiguous_layers"] = qkv_contig
    out["gate_up_contiguous_layers"] = gu_contig
    if qkv_contig < n:
        flag(f"fused QKV contiguity fails on {n - qkv_contig}/{n} layers "
             f"(writer order != recipe order): direct loader must split the fused "
             f"tp_matmul_kquant call into per-tensor calls or gather pointers")
    if gu_contig < n:
        flag(f"fused gate+up contiguity fails on {n - gu_contig}/{n} layers (same fix as QKV)")
    out["recipe_order_mismatch_layers"] = recipe_mismatch_layers if rel_recipe else "n/a (no v3 blk from L0 q tag)"
    if rel_recipe and recipe_mismatch_layers:
        flag(f"recipe intra-layer offsets differ from GGUF writer offsets on "
             f"{recipe_mismatch_layers}/{n} layers: .layer_lp arithmetic cannot be "
             f"reused verbatim for direct GGUF; pointers must come from the tensor table")
    if recipe_span is not None and spans and recipe_span not in spans:
        flag(f"homogeneous recipe span {recipe_span} matches NO actual layer span "
             f"(actual: {sorted(set(spans))})")

    # --- tag homogeneity / v3 eligibility ---
    uniq_tags = sorted(set(t for _l, tags in tag_rows for t in tags))
    out["matrix_types_present"] = uniq_tags
    out["homogeneous_tags"] = len(set(tags for _l, tags in tag_rows)) == 1
    mixed_layers = [l for l, tags in tag_rows if len(set(tags)) > 1]
    out["mixed_tag_layers"] = mixed_layers
    if not out["homogeneous_tags"]:
        flag(f"per-layer matrix tags are NOT homogeneous (types {uniq_tags}, "
             f"mixed layers {mixed_layers}): v3 engine .v3_hom_lp gate rejects this; "
             f"a direct loader must dispatch per-tensor kind instead of one blk_bytes")
    v3_bad = [t for t in uniq_tags if t not in V3_TAG]
    out["v3_eligible"] = not v3_bad and out["homogeneous_tags"]
    if v3_bad:
        flag(f"matrix types {v3_bad} have no v3 tag (engine accepts only Q4_K/Q6_K packed); "
             f"direct-GGUF would need kernels for these types at load")
    # v3 kind words exactly as export_gguf.py builds them (when eligible types)
    words = {}
    for l, tags in tag_rows:
        if all(t in V3_TAG for t in tags):
            w = 0
            for i, t in enumerate(tags):
                w |= V3_TAG[t] << (2 * i)
            words[l] = w
    out["v3_kind_words"] = words
    if words and len(set(words.values())) > 1:
        flag(f"v3 kind words differ across layers: {sorted(set(hex(w) for w in words.values()))}")
    if "token_embd.weight" in g.tensors:
        et = tname(g.tensors["token_embd.weight"][1])
        out["embed_type"] = et
        if et not in V3_TAG:
            flag(f"embed type {et} has no v3 tag (engine requires embed tag in {{2,3}})")
    return out


def render(results):
    lines = []
    for r in results:
        lines.append("=" * 78)
        lines.append(f"FILE {r['path']}")
        lines.append(f"  size={r.get('file_size'):,}B  gguf_v{r.get('gguf_version')}  "
                     f"header_bytes(data_start)={r.get('header_bytes'):,}  "
                     f"kv={r.get('n_kv')} tensors={r.get('n_tensors')}  "
                     f"parse_ms_median={r.get('parse_ms_median')} runs={r.get('parse_ms_runs')}")
        lines.append(f"  types={r.get('type_counter')}  arch={r.get('arch')}  dims={r.get('dims')}")
        lines.append(f"  tokenizer_kv={r.get('tokenizer_kv')}  embed_type={r.get('embed_type')} "
                     f"vocab={r.get('vocab_size')} untied_output={'YES' if r.get('untied_output_weight_present') else 'no (tied)'}")
        lines.append(f"  matrix_types={r.get('matrix_types_present')} homogeneous={r.get('homogeneous_tags')} "
                     f"v3_eligible={r.get('v3_eligible')} mixed_layers={r.get('mixed_tag_layers')}")
        lines.append(f"  spans distinct={r.get('span_distinct')} uniform={r.get('span_uniform')} "
                     f"recipe_span(L0q blk={r.get('recipe_blk_bytes_from_L0q')})={r.get('recipe_span_homogeneous')}")
        lines.append(f"  qkv_contiguous={r.get('qkv_contiguous_layers')} gate_up_contiguous={r.get('gate_up_contiguous_layers')} "
                     f"recipe_order_mismatch_layers={r.get('recipe_order_mismatch_layers')} "
                     f"v3_words_distinct={len(set(r.get('v3_kind_words', {}).values()))}")
        for lt_name in ("layer0", f"layer{r['dims']['n_layers'] - 1}" if r.get('dims') else "layerN"):
            lt = r.get('layers', {}).get(lt_name)
            if not lt:
                continue
            lines.append(f"  --- {lt_name} (span={lt.get('_span'):,}, tags q,k,v,o,gate,up,down={lt.get('_tags_qkvo_gud')}) ---")
            lines.append(f"      {'slot':10s} {'gguf tensor':28s} {'type':6s} {'dims(ggml)':16s} {'rel_off':>12s} {'abs_off':>12s} {'bytes':>12s} {'row_B':>8s}")
            for slot, _suf, _f in RECIPE:
                row = lt[slot]
                lines.append(f"      {slot:10s} {row['name']:28s} {row['type']:6s} {str(row['dims']):16s} "
                             f"{row['rel_off']:>12,} {row['abs_off']:>12,} {str(row['bytes']):>12s} {str(row.get('row_bytes_native','-')):>8s}")
        if r.get('hard_errors'):
            lines.append("  HARD ERRORS:")
            for e in r['hard_errors']:
                lines.append(f"    !! {e}")
        lines.append("  FLAGS:")
        for f in r.get('flags', []):
            lines.append(f"    - {f}")
        if not r.get('flags') and not r.get('hard_errors'):
            lines.append("    (none)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="WS6 GGUF layout probe (11-pointer recipe vs GGUF tensors)")
    ap.add_argument("--gguf", action="append", dest="ggufs",
                    help="GGUF path (repeatable). Default: main-tree Qwen3-0.6B Q4_K_M + Q8_0")
    ap.add_argument("--json", default=None, help="also write machine-readable summary JSON")
    a = ap.parse_args()

    paths = a.ggufs or []
    if not paths:
        for p in DEFAULT_GGUFS:
            if os.path.exists(p):
                paths.append(p)
            else:
                rel = os.path.join("models/gguf", os.path.basename(p))
                if os.path.exists(rel):
                    paths.append(rel)
                else:
                    print(f"skip (absent): {p}", file=sys.stderr)
    if not paths:
        print("no GGUF inputs found", file=sys.stderr)
        return 2

    results = []
    for p in paths:
        try:
            results.append(probe(p))
        except Exception as e:  # AssertionError on bad magic, OSError, struct errors
            print(f"ERROR probing {p}: {type(e).__name__}: {e}", file=sys.stderr)
            results.append({"path": p, "flags": [], "hard_errors": [f"probe failed: {e}"]})
    text = render(results)
    print(text)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1, sort_keys=True)
        print(f"\n[json summary written to {a.json}]")
    return 1 if any(r.get('hard_errors') for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
