#!/usr/bin/env python3
"""
Kernel unit check for the native Q4_K/Q6_K asm kernels (v3).

Builds synthetic packed Q4_K and Q6_K rows in Python (independent packing
following ggml's quantize_row_q4_K / block_q6_K layout), feeds them to the
asm test binary (build/test_math_q4k), and compares against the verified
oracles in gguf_import.py (dequant_q4_k / dequant_q6_k, which correlate
>0.99 vs the Q8_0 reference on all 310 tensors).

Checks:
  - dequant_row_q4k / matmul_q4k_range on a 1024-wide Q4_K row
  - dequant_row_q6k / matmul_q6k_range on a 1024-wide Q6_K row
  - a real GGUF row (blk.0.attn_q.weight row 0) dequantized by asm vs
    gguf_import.tensor_f32 -- the headline kernel-vs-oracle number.

Aux packing (inverse of ggml get_scale_min_k4), from quantize_row_q4_K:
  j<4 : aux[j]=sc[j], aux[j+4]=mn[j]
  j>=4: aux[j+4] |= (sc[j]&15) | ((mn[j]&15)<<4);
        aux[j-4] |= ((sc[j]>>4)<<6); aux[j] |= ((mn[j]>>4)<<6)
qs packing: for blk in 0..3, l in 0..31: qs[blk*32+l] = L[blk*64+l] | (L[blk*64+32+l]<<4)
Q6_K packing: per 128-half h, l in 0..31, is=l//16:
  ql[h*64+l] |= q1&15 | ((q3&15)<<4); ql[h*64+32+l] |= q2&15 | ((q4&15)<<4)
  qh[h*32+l] |= ((q1>>4)&3) | (((q2>>4)&3)<<2) | (((q3>>4)&3)<<4) | (((q4>>4)&3)<<6)
"""

import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, "scripts")
from gguf_import import GGUF, dequant_q4_k, dequant_q6_k  # noqa: E402

BIN = sys.argv[1] if len(sys.argv) > 1 else "build/test_math_q4k"
GGUF_PATH = sys.argv[2] if len(sys.argv) > 2 else "models/gguf/Qwen3-0.6B-Q4_K_M.gguf"

K = 1024
NB = K // 256


def pack_q4k_row(floats256x4):
    """floats256x4: (NB,256) f32 -> packed bytes (NB*144), independent of asm."""
    rng_scales = []
    blocks = []
    for nb_i in range(floats256x4.shape[0]):
        row = floats256x4[nb_i]
        d, dmin = 0.01, 0.005
        sc = np.zeros(8, dtype=np.int32)
        mn = np.zeros(8, dtype=np.int32)
        L = np.zeros(256, dtype=np.uint8)
        for j in range(8):
            seg = row[j * 32:(j + 1) * 32].astype(np.float64)
            lo, hi = float(seg.min()), float(seg.max())
            m = -lo if lo < 0 else 0.0
            s = (hi - lo) / 15.0 if hi > lo else 0.05
            mn[j] = int(round(m / dmin))
            sc[j] = int(round(s / d))
            sc[j] = min(max(sc[j], 0), 63)
            mn[j] = min(max(mn[j], 0), 63)
            d_eff = d * sc[j]
            m_eff = dmin * mn[j]
            if d_eff > 0:
                q = np.clip(np.rint((seg + m_eff) / d_eff), 0, 15).astype(np.uint8)
            else:
                q = np.zeros(32, dtype=np.uint8)
            L[j * 32:(j + 1) * 32] = q
        aux = bytearray(12)
        for j in range(8):
            if j < 4:
                aux[j] = sc[j]
                aux[j + 4] = mn[j]
            else:
                aux[j + 4] |= (sc[j] & 15) | ((mn[j] & 15) << 4)
                aux[j - 4] |= ((sc[j] >> 4) << 6)
                aux[j] |= ((mn[j] >> 4) << 6)
        qs = bytearray(128)
        for blk in range(4):
            for l in range(32):
                qs[blk * 32 + l] = int(L[blk * 64 + l]) | (int(L[blk * 64 + 32 + l]) << 4)
        hdr = struct.pack("<ee", np.float16(d), np.float16(dmin))
        blocks.append(hdr + bytes(aux) + bytes(qs))
    return b"".join(blocks)


def pack_q6k_row(floats256x4):
    blocks = []
    for nb_i in range(floats256x4.shape[0]):
        row = floats256x4[nb_i].astype(np.float64)
        d = 0.002
        ql = bytearray(128)
        qh = bytearray(64)
        scales = np.zeros(16, dtype=np.int8)
        Q = np.zeros(256, dtype=np.int64)
        for h in range(2):
            for sub in range(8):
                seg = row[h * 128 + sub * 16:h * 128 + (sub + 1) * 16]
                amax = float(np.max(np.abs(seg))) if seg.size else 0.0
                s = int(round((amax / 31.0) / d)) if amax > 0 else 1
                s = min(max(s, -127), 127)
                scales[h * 8 + sub] = np.int8(s)
                eff = d * s
                if eff != 0:
                    q = np.clip(np.rint(seg / eff) + 32, 0, 63).astype(np.int64)
                else:
                    q = np.full(16, 32, dtype=np.int64)
                Q[h * 128 + sub * 16:h * 128 + (sub + 1) * 16] = q
        for h in range(2):
            for l in range(32):
                is_ = l // 16
                q1 = int(Q[h * 128 + l])
                q2 = int(Q[h * 128 + 32 + l])
                q3 = int(Q[h * 128 + 64 + l])
                q4 = int(Q[h * 128 + 96 + l])
                ql[h * 64 + l] = (q1 & 15) | ((q3 & 15) << 4)
                ql[h * 64 + 32 + l] = (q2 & 15) | ((q4 & 15) << 4)
                qh[h * 32 + l] = (((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2)
                                  | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6))
        blocks.append(bytes(ql) + bytes(qh) + scales.tobytes()
                      + np.float16(d).tobytes())
    return b"".join(blocks)


def main():
    rng = np.random.default_rng(7)
    w4 = rng.normal(0, 0.05, size=(NB, 256)).astype(np.float32)
    w6 = rng.normal(0, 0.05, size=(NB, 256)).astype(np.float32)
    x = rng.normal(0, 1.0, size=K).astype(np.float32)

    packed4 = pack_q4k_row(w4)
    packed6 = pack_q6k_row(w6)
    assert len(packed4) == NB * 144 and len(packed6) == NB * 210

    # real GGUF row: blk.0.attn_q.weight row 0 (Q4_K, K=1024)
    g = GGUF(GGUF_PATH)
    dims, typ, off = g.tensors["blk.0.attn_q.weight"]
    gguf_row4 = bytes(g._mm[g.data_start + off:g.data_start + off + NB * 144])
    ref_gguf_row4 = g.tensor_f32("blk.0.attn_q.weight")[0].astype(np.float32)

    # 8 distinct rows for the multi-row matmul check (rows 1..7 reuse the
    # packed row with different content so row-addressing bugs show up)
    rng2 = np.random.default_rng(99)
    packed4_8 = b"".join(pack_q4k_row(rng2.normal(0, 0.05, size=(NB, 256)).astype(np.float32)) for _ in range(8))
    packed6_8 = b"".join(pack_q6k_row(rng2.normal(0, 0.05, size=(NB, 256)).astype(np.float32)) for _ in range(8))
    payload = x.tobytes() + packed4_8 + packed6_8 + gguf_row4
    proc = subprocess.run([BIN], input=payload, capture_output=True)
    if proc.returncode != 0:
        print(proc.stderr.decode(errors="replace"))
        raise SystemExit(f"asm kernel binary failed rc={proc.returncode}")
    raw = proc.stdout
    n_deq = K * 3
    total_f32 = n_deq + 16  # deq4, deq6, deq_gguf (K each) + mm4 x8, mm6 x8
    assert len(raw) == total_f32 * 4, f"got {len(raw)} bytes, want {total_f32*4}"
    out = np.frombuffer(raw, dtype="<f4")
    deq4, deq6, deqgg = out[0:K], out[K:2 * K], out[2 * K:3 * K]
    mm4v, mm6v = out[3 * K:3 * K + 8], out[3 * K + 8:3 * K + 16]
    mm4, mm6 = float(mm4v[0]), float(mm6v[0])

    # binary dequants row 0 of the 8-row blocks (slots in_p4/in_p6 start there)
    ref4 = dequant_q4_k(np.frombuffer(packed4_8[:576], dtype=np.uint8), K).astype(np.float32)
    ref6 = dequant_q6_k(np.frombuffer(packed6_8[:840], dtype=np.uint8), K).astype(np.float32)
    ref_mm4 = float(np.dot(ref4.astype(np.float64), x.astype(np.float64)))
    ref_mm6 = float(np.dot(ref6.astype(np.float64), x.astype(np.float64)))

    e_deq4 = float(np.max(np.abs(deq4 - ref4)))
    e_deq6 = float(np.max(np.abs(deq6 - ref6)))
    e_gguf = float(np.max(np.abs(deqgg - ref_gguf_row4)))
    e_mm4 = abs(mm4 - ref_mm4)
    e_mm6 = abs(mm6 - ref_mm6)

    print("=== Q4_K/Q6_K asm kernel unit check ===")
    print(f"dequant_row_q4k  synthetic row : max_abs_diff = {e_deq4:.3e}")
    print(f"dequant_row_q6k  synthetic row : max_abs_diff = {e_deq6:.3e}")
    print(f"dequant_row_q4k  GGUF blk.0.attn_q row0 vs gguf_import.tensor_f32:")
    print(f"                 max_abs_diff = {e_gguf:.3e}  (row absmax={float(np.max(np.abs(ref_gguf_row4))):.4f})")
    print(f"matmul_q4k_range dot           : |asm-ref| = {e_mm4:.3e}  (ref={ref_mm4:.6f}, asm={mm4:.6f})")
    print(f"matmul_q6k_range dot           : |asm-ref| = {e_mm6:.3e}  (ref={ref_mm6:.6f}, asm={mm6:.6f})")
    # multi-row (8 rows) oracle comparison -- catches row-addressing bugs
    rng3 = np.random.default_rng(99)
    e_mm4_8 = e_mm6_8 = 0.0
    for r in range(8):
        w4r = dequant_q4_k(np.frombuffer(packed4_8[r * 576:(r+1) * 576], dtype=np.uint8), K).astype(np.float64)
        w6r = dequant_q6_k(np.frombuffer(packed6_8[r * 840:(r+1) * 840], dtype=np.uint8), K).astype(np.float64)
        e_mm4_8 = max(e_mm4_8, abs(float(mm4v[r]) - float(w4r @ x.astype(np.float64))))
        e_mm6_8 = max(e_mm6_8, abs(float(mm6v[r]) - float(w6r @ x.astype(np.float64))))
    print(f"matmul_q4k_range 8-row max err : {e_mm4_8:.3e}")
    print(f"matmul_q6k_range 8-row max err : {e_mm6_8:.3e}")
    assert e_mm4_8 < 1e-3, e_mm4_8
    assert e_mm6_8 < 1e-3, e_mm6_8

    assert e_deq4 < 1e-5, e_deq4
    assert e_deq6 < 1e-5, e_deq6
    assert e_gguf < 1e-5, e_gguf
    assert e_mm4 < 1e-3, (e_mm4, ref_mm4)
    assert e_mm6 < 1e-3, (e_mm6, ref_mm6)
    print("Q4_K/Q6_K KERNEL UNIT CHECK PASSED")


if __name__ == "__main__":
    main()
