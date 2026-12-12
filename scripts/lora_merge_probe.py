#!/usr/bin/env python3
"""
LoRA merge-at-export probe (WS7) — PEFT discovery + float merge + verification.

WHAT THIS IS
  A standalone probe proving the merge-at-export math for PEFT LoRA adapters
  against this repo's conventions, WITHOUT touching the engine or the
  exporter. It discovers lora_A/lora_B pairs in an adapter safetensors file
  (adapter_config.json supplies r / lora_alpha), merges

      W_new = W + (alpha / r) * B @ A          (all in float32)

  prints per-target statistics, and verifies two identities:
    (a) delta identity:   W_new - W == scaling * B @ A
        (checked against a float64 ideal; bound scales with |W_new|),
    (b) forward equivalence:  W_new @ x == W @ x + scaling * B @ (A @ x)
        (float32, the runtime-adapter form; <= 1e-6 absolute on the
        synthetic path, scaled bound on real bases).
  Exit code: 0 verified, 1 verification FAILED, 2 discovery/usage error.

NO REAL ADAPTER WAS FOUND ON DISK when this probe was written (searched
models/ in the worktree and the main tree plus the HF cache, read-only;
`peft` is not installed here). The default path therefore builds a tiny
labelled-SYNTHETIC adapter (seeded random tensors; toy dims echoing
Qwen3-0.6B target names but NOT real weights) and round-trips it through a
real adapter_model.safetensors + adapter_config.json in a temp dir, so the
SAME discovery/merge code runs as for a real file. Synthetic results prove
algebra only — nothing about any trained adapter's quality or scale.

CONVENTIONS FOLLOWED (scripts/export_weights.py, scripts/gguf_import.py)
  - Safetensors read via export_weights.load_safetensors_header /
    read_tensor_f32 (BF16/F32/F16 -> float32), imported the way
    gguf_import.py does (`import export_weights as ew`).
  - HF base names:  model.layers.{l}.self_attn.q_proj.weight etc.,
    shape [out, in] (export_weights proj_specs).
  - PEFT adapter keys wrap them:
      base_model.model.model.layers.{l}.self_attn.q_proj.lora_A.default.weight  [r, in]
      base_model.model.model.layers.{l}.self_attn.q_proj.lora_B.default.weight  [out, r]
    Discovery also accepts a missing `.default` adapter-name segment and
    resolves the target against candidate base keys (see
    candidate_base_keys); in real-base mode the candidate that EXISTS in
    the base header wins, so prefix variants cannot silently mis-merge.
  - Merge happens in FLOAT, before any quantizer. This probe never
    quantizes and never reads/writes .asmbin or GGUF. The intended seam
    for a future exporter integration is inside
    export_weights.export_model(), between read_tensor_f32() and
    quantize_matrix_q8_0_row_split() — NOT implemented here (probe only,
    runtime adapter application is explicitly NOT prototyped).

Usage:
  python3 scripts/lora_merge_probe.py                     # synthetic self-test
  python3 scripts/lora_merge_probe.py --adapter-dir D --base-dir M
  python3 scripts/lora_merge_probe.py --adapter-dir D     # stats only (no base)
  python3 scripts/lora_merge_probe.py --json-out stats.json [--out-dir D]
"""

import argparse
import json
import os
import re
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew  # same import convention as gguf_import.py

LORA_RE = re.compile(
    r"^(?P<target>.+?)\.lora_(?P<kind>[AB])(?:\.(?P<adapter>[^.]+))?\.weight$"
)
STRIP_PREFIXES = ("base_model.model.", "base_model.")


def candidate_base_keys(target: str):
    """HF base-weight keys a PEFT target may refer to (existing key wins)."""
    cands = [target + ".weight"]
    t = target
    for p in STRIP_PREFIXES:
        if t.startswith(p):
            cands.append(t[len(p):] + ".weight")
            t = t[len(p):]
    if t.startswith("model.model."):
        cands.append(t[len("model."):] + ".weight")
        t = t[len("model."):]
    if t and not t.startswith("model."):
        cands.append("model." + t + ".weight")
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def normalise_target(target: str) -> str:
    """Canonical HF key for display/stats (real merge re-resolves vs base)."""
    t = target
    while t.startswith("base_model."):
        t = t[len("base_model."):]
    if t.startswith("model.model."):
        t = t[len("model."):]
    return t + ".weight"


def discover_pairs(tensor_names):
    """Group lora_A/lora_B keys. Returns (pairs, passthrough, errors).

    pairs: canonical_key -> {target, A, B, adapters}
    passthrough: non-LoRA adapter tensors (e.g. modules_to_save copies
    such as an lm_head) — reported, never merged by this probe.
    """
    pairs, passthrough = {}, []
    for name in tensor_names:
        m = LORA_RE.match(name)
        if not m:
            passthrough.append(name)
            continue
        key = normalise_target(m.group("target"))
        slot = pairs.setdefault(
            key,
            {"target": m.group("target"), "A": None, "B": None, "adapters": set()},
        )
        slot[m.group("kind")] = name
        slot["adapters"].add(m.group("adapter") or "")
    errors = []
    for key, slot in pairs.items():
        if slot["A"] is None or slot["B"] is None:
            errors.append(
                f"unpaired LoRA tensors for {key}: A={slot['A']} B={slot['B']}"
            )
        if len(slot["adapters"]) > 1:
            errors.append(
                f"multiple named adapters for {key}: {sorted(slot['adapters'])}"
                " (probe merges one adapter at a time)"
            )
    return pairs, passthrough, errors


def scaling_for(config, canonical_key, target, r_eff):
    """PEFT scaling alpha/r; alpha_pattern (substring match) wins per module."""
    if "lora_alpha" not in config:
        raise ValueError("adapter_config.json has no lora_alpha (refusing to guess)")
    if config.get("use_rslora"):
        print("WARN: adapter_config use_rslora=true (PEFT scaling alpha/sqrt(r));"
              " this probe merges with classic alpha/r per brief — results INVALID for rsLoRA adapters",
              file=sys.stderr)
    alpha = float(config["lora_alpha"])
    for pat, val in (config.get("alpha_pattern") or {}).items():
        if pat == target or pat == canonical_key or pat in target or pat in canonical_key:
            alpha = float(val)
            break
    return (alpha / r_eff if r_eff > 0 else 0.0), alpha


def load_safetensors_dir(model_dir):
    """model.safetensors, else first model-*.safetensors shard (header there).

    Follows the repo's merged-monolith convention; returns
    (path, {name: (f32 ndarray)}, header_dict) with tensors on demand
    via a lazy dict-like accessor — here eagerly loaded (probe scope).
    """
    import glob as _glob

    path = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(path):
        shards = sorted(_glob.glob(os.path.join(model_dir, "model-*.safetensors")))
        path = shards[0] if shards else path
    hdr, data_offset = ew.load_safetensors_header(path)
    tensors = {}
    with open(path, "rb") as f:
        for name in hdr:
            if name != "__metadata__":
                tensors[name] = ew.read_tensor_f32(f, hdr, data_offset, name)
    return path, tensors, hdr


def write_safetensors(path, tensors_f32):
    """Minimal safetensors writer (F32, no shared memory) for the synthetic
    round-trip and the optional --out-dir merged export."""
    entries = {}
    chunks = []
    offset = 0
    for name in sorted(tensors_f32):
        arr = np.ascontiguousarray(tensors_f32[name], dtype=np.float32)
        raw = arr.tobytes()
        entries[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct_pack_q(len(hdr)))
        f.write(hdr)
        for c in chunks:
            f.write(c)


def struct_pack_q(n):
    import struct as _s

    return _s.pack("<Q", n)


def resolve_base_key(slot, base_tensors):
    for cand in candidate_base_keys(slot["target"]):
        if cand in base_tensors:
            return cand
    return None


def merge_one(W, A, B, scaling):
    """Float merge: W + scaling * B @ A (float32). Shapes [out,in]=[out,r]@[r,in]."""
    A32 = A.astype(np.float32, copy=False)
    B32 = B.astype(np.float32, copy=False)
    delta64 = np.asarray(B32, dtype=np.float64) @ np.asarray(A32, dtype=np.float64)
    delta = (np.float32(scaling) * delta64.astype(np.float32)).astype(np.float32)
    return (W.astype(np.float32, copy=False) + delta).astype(np.float32), delta


def stats_block(label, base, merged, delta, A, B, scaling):
    def mm(a):
        return {
            "min": float(a.min()),
            "max": float(a.max()),
            "mean": float(a.mean()),
            "std": float(a.std()),
            "fro": float(np.linalg.norm(a.astype(np.float64))),
        }

    d64 = np.asarray(B, dtype=np.float64) @ np.asarray(A, dtype=np.float64)
    ideal = np.asarray(base, dtype=np.float64) + float(scaling) * d64
    err = np.abs(np.asarray(merged, dtype=np.float64) - ideal)
    err_bound = 1e-5 * max(1.0, float(np.max(np.abs(ideal))))
    delta_err = np.abs(
        (np.asarray(merged, dtype=np.float64) - np.asarray(base, dtype=np.float64))
        - float(scaling) * d64
    )
    return {
        "target": label,
        "shape": list(base.shape),
        "rank_r": int(A.shape[0]),
        "scaling": float(scaling),
        "base": mm(base),
        "merged": mm(merged),
        "delta": mm(delta),
        "delta_fro_rel_to_base": (
            float(
                np.linalg.norm(delta.astype(np.float64))
                / np.linalg.norm(base.astype(np.float64))
            )
            if float(np.linalg.norm(base.astype(np.float64))) > 0
            else None
        ),
        "delta_identity_maxabs_vs_float64_ideal": float(delta_err.max()),
        "merge_maxabs_vs_float64_ideal": float(err.max()),
        "identity_bound": float(err_bound),
        "identity_ok": bool(err.max() <= err_bound),
    }


def forward_residual(W, Wm, A, B, scaling, rng, n_vec=4):
    """Max |Wm@x - (W@x + s*B@(A@x))| over random probes (float32 path)."""
    worst = 0.0
    for _ in range(n_vec):
        x = rng.standard_normal(W.shape[1]).astype(np.float32)
        lhs = (Wm.astype(np.float32) @ x).astype(np.float32)
        rhs = (
            W.astype(np.float32) @ x
            + np.float32(scaling) * (B.astype(np.float32) @ (A.astype(np.float32) @ x))
        ).astype(np.float32)
        worst = max(worst, float(np.max(np.abs(lhs - rhs))))
    return worst


def run_merge(adapter_tensors, config, base_tensors, rng, label="REAL"):
    pairs, passthrough, errors = discover_pairs(list(adapter_tensors))
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return None, 2
    if not pairs:
        print("ERROR: no lora_A/lora_B pairs discovered", file=sys.stderr)
        return None, 2
    r_cfg = int(config.get("r", 0))
    results, fails = [], 0
    for key in sorted(pairs):
        slot = pairs[key]
        A = adapter_tensors[slot["A"]]
        B = adapter_tensors[slot["B"]]
        r_eff = int(A.shape[0]) if A.ndim == 2 else 0
        # Shape contract: A [r, in], B [out, r]
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]:
            print(f"ERROR: {key}: A{A.shape} B{B.shape} rank mismatch", file=sys.stderr)
            return None, 2
        if r_cfg and r_eff != r_cfg:
            print(
                f"WARN: {key}: adapter_config r={r_cfg} but A rows={r_eff}"
                " (using A rows; config may be stale)",
                file=sys.stderr,
            )
        scaling, alpha = scaling_for(config, key, slot["target"], r_eff)
        base_key = resolve_base_key(slot, base_tensors) if base_tensors else None
        if base_tensors is not None and base_key is None:
            print(f"ERROR: {key}: no base tensor matches {candidate_base_keys(slot['target'])}", file=sys.stderr)
            return None, 2
        if base_tensors is not None:
            W = base_tensors[base_key]
            if tuple(W.shape) != (B.shape[0], A.shape[1]):
                print(f"ERROR: {key}: base {W.shape} != (B.rows, A.cols)=({B.shape[0]},{A.shape[1]})", file=sys.stderr)
                return None, 2
        else:
            W = np.zeros((B.shape[0], A.shape[1]), dtype=np.float32)
        if len(slot["adapters"]) > 1:
            print(f"ERROR: {key}: multiple adapters {sorted(slot['adapters'])}", file=sys.stderr)
            return None, 2
        Wm, delta = merge_one(W, A, B, scaling)
        st = stats_block(base_key or key, W, Wm, delta, A, B, scaling)
        st["alpha"] = alpha
        st["adapter_A_key"] = slot["A"]
        st["adapter_B_key"] = slot["B"]
        fw = forward_residual(W, Wm, A, B, scaling, rng)
        st["forward_residual_maxabs"] = fw
        # Forward bound: float32 round-off grows with magnitude; synthetic
        # unit-scale tensors must be <= 1e-6, real bases use scaled bound.
        fbound = 1e-6 if label == "SYNTHETIC" else 1e-5 * max(
            1.0, float(np.max(np.abs(Wm))) * max(1.0, float(np.linalg.norm(np.ones(W.shape[1]))))
        )
        st["forward_bound"] = fbound
        st["forward_ok"] = bool(fw <= fbound)
        if not (st["identity_ok"] and st["forward_ok"]):
            fails += 1
        st["merged_tensor"] = Wm
        st["base_shape"] = list(W.shape)
        results.append(st)
    if passthrough and any("lora" in n.lower() for n in passthrough):
        print(f"WARN: unrecognised lora-like tensors not merged: {sorted(passthrough)}", file=sys.stderr)
    payload = {
        "kind": label,
        "config": {k: config.get(k) for k in ("r", "lora_alpha", "target_modules", "bias", "task_type") if k in config},
        "n_pairs": len(results),
        "passthrough_tensors": sorted(passthrough),
        "targets": [{k: v for k, v in r.items() if k != "merged_tensor"} for r in results],
        "merged": {r["target"]: r["merged_tensor"] for r in results},
        "verified": fails == 0,
    }
    return payload, (1 if fails else 0)


def build_synthetic(tmpdir):
    """Tiny labelled synthetic adapter + base (seeded). Round-trips through
    real safetensors files so discovery/merge code is exercised intact."""
    rng = np.random.default_rng(20261212)
    r, alpha = 4, 8.0
    dim, kv_dim, hid = 32, 16, 64  # toy dims; names echo Qwen3-0.6B targets
    specs = [
        ("model.layers.0.self_attn.q_proj", kv_dim * 2, dim),
        ("model.layers.0.self_attn.k_proj", kv_dim, dim),
        ("model.layers.0.mlp.gate_proj", hid, dim),
        ("model.layers.0.mlp.down_proj", dim, hid),
        ("model.layers.1.self_attn.o_proj", dim, kv_dim * 2),
    ]
    base, adapter = {}, {}
    for target, outd, ind in specs:
        base[target + ".weight"] = (0.05 * rng.standard_normal((outd, ind))).astype(np.float32)
        adapter[f"base_model.model.{target}.lora_A.default.weight"] = (
            0.10 * rng.standard_normal((r, ind))
        ).astype(np.float32)
        adapter[f"base_model.model.{target}.lora_B.default.weight"] = (
            0.10 * rng.standard_normal((outd, r))
        ).astype(np.float32)
    # A passthrough tensor (modules_to_save style) — must be reported, not merged.
    adapter["base_model.model.lm_head.weight"] = (0.05 * rng.standard_normal((dim, dim))).astype(np.float32)
    config = {
        "r": r,
        "lora_alpha": alpha,
        "target_modules": ["q_proj", "k_proj", "o_proj", "gate_proj", "down_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    write_safetensors(os.path.join(tmpdir, "adapter_model.safetensors"), adapter)
    write_safetensors(os.path.join(tmpdir, "model.safetensors"), base)
    with open(os.path.join(tmpdir, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return base, adapter, config, rng


def print_payload(payload):
    print(f"kind={payload['kind']} pairs={payload['n_pairs']} verified={payload['verified']}")
    if payload["passthrough_tensors"]:
        print("passthrough (not merged):", ", ".join(payload["passthrough_tensors"]))
    for t in payload["targets"]:
        _rel = t["delta_fro_rel_to_base"]
        _rel_s = f"{_rel:.4g}" if _rel is not None else "n/a (stats-only, zero base)"
        print(
            f"- {t['target']} shape={t['shape']} r={t['rank_r']} alpha={t['alpha']} "
            f"scaling={t['scaling']:.4g} delta_fro_rel={_rel_s} "
            f"identity_maxabs={t['merge_maxabs_vs_float64_ideal']:.3g} forward_maxabs={t['forward_residual_maxabs']:.3g} "
            f"ok={t['identity_ok'] and t['forward_ok']}"
        )


def main():
    ap = argparse.ArgumentParser(description="LoRA merge-at-export probe (WS7)")
    ap.add_argument("--adapter-dir", default=None, help="Dir with adapter_model.safetensors + adapter_config.json")
    ap.add_argument("--base-dir", default=None, help="Dir with base model.safetensors (+ config.json); omit with --adapter-dir for stats-only")
    ap.add_argument("--json-out", default=None, help="Write JSON stats here")
    ap.add_argument("--out-dir", default=None, help="Write merged float tensors (model.safetensors) here; real merges only")
    args = ap.parse_args()
    rng = np.random.default_rng(20261212)

    if args.adapter_dir is None and args.base_dir is None:
        with tempfile.TemporaryDirectory(prefix="ws7-lora-synth-") as td:
            build_synthetic(td)
            with open(os.path.join(td, "adapter_config.json"), encoding="utf-8") as f:
                cfg = json.load(f)
            # adapter file is adapter_model.safetensors — load explicitly:
            apath = os.path.join(td, "adapter_model.safetensors")
            hdr, doff = ew.load_safetensors_header(apath)
            adapter_tensors = {}
            with open(apath, "rb") as f:
                for n in hdr:
                    if n != "__metadata__":
                        adapter_tensors[n] = ew.read_tensor_f32(f, hdr, doff, n)
            bpath = os.path.join(td, "model.safetensors")
            bhdr, bdoff = ew.load_safetensors_header(bpath)
            base_tensors = {}
            with open(bpath, "rb") as f:
                for n in bhdr:
                    if n != "__metadata__":
                        base_tensors[n] = ew.read_tensor_f32(f, bhdr, bdoff, n)
            payload, code = run_merge(adapter_tensors, cfg, base_tensors, rng, label="SYNTHETIC")
            if payload is None:
                return code
            print("[SYNTHETIC] tiny seeded adapter (toy dims, NOT real weights) — algebra proof only")
            print_payload(payload)
            assert payload["verified"], "synthetic verification FAILED"
            assert code == 0
            if args.json_out:
                _dump(args, payload)
            return 0

    if args.adapter_dir is None:
        print("ERROR: --base-dir requires --adapter-dir", file=sys.stderr)
        return 2
    cfg_path = os.path.join(args.adapter_dir, "adapter_config.json")
    if not os.path.exists(cfg_path):
        print(f"ERROR: missing {cfg_path}", file=sys.stderr)
        return 2
    with open(cfg_path, encoding="utf-8") as f:
        config = json.load(f)
    apath = os.path.join(args.adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(apath):
        print(f"ERROR: missing {apath}", file=sys.stderr)
        return 2
    hdr, doff = ew.load_safetensors_header(apath)
    adapter_tensors = {}
    with open(apath, "rb") as f:
        for n in hdr:
            if n != "__metadata__":
                adapter_tensors[n] = ew.read_tensor_f32(f, hdr, doff, n)
    base_tensors = None
    if args.base_dir:
        _, base_tensors, _ = load_safetensors_dir(args.base_dir)
    payload, code = run_merge(adapter_tensors, config, base_tensors, rng, label="REAL")
    if payload is None:
        return code
    print_payload(payload)
    if args.json_out:
        _dump(args, payload)
    if args.out_dir and args.base_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        merged_all = dict(base_tensors)
        merged_all.update(payload["merged"])
        write_safetensors(os.path.join(args.out_dir, "model.safetensors"), merged_all)
        print(f"wrote merged float model.safetensors -> {args.out_dir} (NOT quantized; feed export_weights seam)")
    return code


def _dump(args, payload):
    pub = {k: v for k, v in payload.items() if k != "merged"}
    pub["targets"] = payload["targets"]
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(pub, f, indent=2)
    print(f"wrote stats -> {args.json_out}")


if __name__ == "__main__":
    sys.exit(main())
