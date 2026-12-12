#!/usr/bin/env python3
"""Kernel unit check for WS2 Q5_K/Q2_K/Q3_K asm kernels vs fixed Python oracles."""
import struct, subprocess, sys
import numpy as np
sys.path.insert(0, "scripts")
from gguf_import import GGUF, dequant_q5_k, dequant_q2_k, dequant_q3_k

BIN = sys.argv[1] if len(sys.argv) > 1 else "build/test_math_k123"
GGUF5 = sys.argv[2] if len(sys.argv) > 2 else "/home/jon/code/withcursor/llm.asm/models/gguf/Qwen3.5-0.8B-Q4_K_M.gguf"
K, NB = 1024, 4
BLK = {"q5": 176, "q2": 84, "q3": 110}

def pack_q5k_row(rows):  # rows: (NB,256) f32 -> bytes; inverse of ggml dequant (cf. quantize_row_q5_K_ref)
    blocks = []
    for nb_i in range(rows.shape[0]):
        row = rows[nb_i].astype(np.float64)
        d, dmin = 0.01, 0.005
        sc = np.zeros(8, dtype=np.uint8); mn = np.zeros(8, dtype=np.uint8)
        L = np.zeros(256, dtype=np.uint8)
        for j in range(8):
            seg = row[j*32:(j+1)*32]
            lo, hi = float(seg.min()), float(seg.max())
            m = -lo if lo < 0 else 0.0; s = (hi-lo)/31.0 if hi > lo else 0.002
            sc[j] = min(63, max(0, int(round(s/d)))); mn[j] = min(63, max(0, int(round(m/dmin))))
            a = d*sc[j]; b = dmin*mn[j]
            q = np.clip(np.rint((seg+b)/a), 0, 31).astype(np.uint8) if a > 0 else np.zeros(32, dtype=np.uint8)
            L[j*32:(j+1)*32] = q
        aux = bytearray(12)
        for j in range(8):
            if j < 4: aux[j] = sc[j]; aux[j+4] = mn[j]
            else:
                aux[j+4] |= (sc[j] & 15) | ((mn[j] & 15) << 4)
                aux[j-4] |= ((sc[j] >> 4) << 6); aux[j] |= ((mn[j] >> 4) << 6)
        qh = bytearray(32); qs = bytearray(128)
        m1, m2 = 1, 2
        for n in range(0, 256, 64):
            for j in range(32):
                l1 = int(L[n+j]); l2 = int(L[n+j+32])
                if l1 > 15: l1 -= 16; qh[j] |= m1
                if l2 > 15: l2 -= 16; qh[j] |= m2
                qs[(n//64)*32+j] = l1 | (l2 << 4)
            m1 <<= 2; m2 <<= 2
        blocks.append(struct.pack("<ee", np.float16(d), np.float16(dmin)) + bytes(aux) + bytes(qh) + bytes(qs))
    return b"".join(blocks)

def pack_q2k_row(rows):  # inverse of dequant_q2_k: 16 sub-blocks of 16, scale byte = sc|(mn<<4)
    blocks = []
    for nb_i in range(rows.shape[0]):
        row = rows[nb_i].astype(np.float64)
        d, dmin = 0.02, 0.01
        scales = bytearray(16); L = np.zeros(256, dtype=np.uint8)
        for j in range(16):
            seg = row[j*16:(j+1)*16]
            lo, hi = float(seg.min()), float(seg.max())
            m = -lo if lo < 0 else 0.0; s = (hi-lo)/3.0 if hi > lo else 0.01
            sci = min(15, max(0, int(round(s/d)))); mni = min(15, max(0, int(round(m/dmin))))
            scales[j] = sci | (mni << 4)
            a = d*sci; b = dmin*mni
            L[j*16:(j+1)*16] = np.clip(np.rint((seg+b)/a), 0, 3).astype(np.uint8) if a > 0 else np.zeros(16, dtype=np.uint8)
        qs = bytearray(64)
        for n in range(0, 256, 128):
            for l in range(32):
                qs[(n//128)*32+l] = int(L[n+l]) | (int(L[n+l+32]) << 2) | (int(L[n+l+64]) << 4) | (int(L[n+l+96]) << 6)
        blocks.append(bytes(scales) + bytes(qs) + struct.pack("<ee", np.float16(d), np.float16(dmin)))
    return b"".join(blocks)

def aux_shuffle(scales16):  # ggml quantize_row_q3_K_ref inverse packing: scales-32 in [-32,31] -> +32 in [0,63]
    y = np.zeros(12, dtype=np.uint8)
    for j in range(16):
        l = int(scales16[j]) + 32
        l = max(0, min(63, l))
        if j < 8: y[j] = l & 0xF
        else: y[j-8] |= ((l & 0xF) << 4)
        l >>= 4
        y[j % 4 + 8] |= (l << (2*(j//4)))
    return y.tobytes()

def pack_q3k_row(rows):  # inverse of dequant_q3_k: value = d*sc*(q2 - (bit?0:4)), q2 in [0,3]
    blocks = []
    for nb_i in range(rows.shape[0]):
        row = rows[nb_i].astype(np.float64)
        d = 0.01
        sc16 = np.zeros(16, dtype=np.int64); L = np.zeros(256, dtype=np.int64)
        for j in range(16):
            seg = row[j*16:(j+1)*16]
            amax = float(np.max(np.abs(seg)))
            # choose sc-32 = rint(amax/(7*d)) clipped to [-32,31] (value range factor [-4,3])
            sci = int(round(amax/(7.0*d))) if amax > 0 else 1
            sci = min(31, max(-32, sci))
            if sci == 0: sci = 1
            sc16[j] = sci
            dl = d*sci
            qu = np.clip(np.rint(seg/dl), -4, 3).astype(np.int64)
            L[j*16:(j+1)*16] = qu + 4  # [0,7]
        hm = bytearray(32); m = 0; bit = 1
        for jj in range(256):
            if L[jj] > 3:
                hm[m] |= bit; L[jj] -= 4
            m += 1
            if m == 32: m = 0; bit <<= 1
        qs = bytearray(64)
        for n in range(0, 256, 128):
            for l in range(32):
                qs[(n//128)*32+l] = int(L[n+l]) | (int(L[n+l+32]) << 2) | (int(L[n+l+64]) << 4) | (int(L[n+l+96]) << 6)
        blocks.append(bytes(hm) + bytes(qs) + aux_shuffle(sc16) + np.float16(d).tobytes())
    return b"".join(blocks)

def main():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1.0, size=K).astype(np.float32)
    w5 = rng.normal(0, 0.05, size=(NB, 256)).astype(np.float32)
    w2 = rng.normal(0, 0.05, size=(NB, 256)).astype(np.float32)
    w3 = rng.normal(0, 0.05, size=(NB, 256)).astype(np.float32)
    p5, p2, p3 = pack_q5k_row(w5), pack_q2k_row(w2), pack_q3k_row(w3)
    assert len(p5) == NB*176 and len(p2) == NB*84 and len(p3) == NB*110
    # 8 distinct rows for multi-row matmul
    rng2 = np.random.default_rng(99)
    p5_8 = b"".join(pack_q5k_row(rng2.normal(0, 0.05, size=(NB, 256)).astype(np.float32)) for _ in range(8))
    p2_8 = b"".join(pack_q2k_row(rng2.normal(0, 0.05, size=(NB, 256)).astype(np.float32)) for _ in range(8))
    p3_8 = b"".join(pack_q3k_row(rng2.normal(0, 0.05, size=(NB, 256)).astype(np.float32)) for _ in range(8))
    # real GGUF Q5_K row 0 (blk.0.attn_qkv.weight, K=1024)
    g = GGUF(GGUF5)
    dims, typ, off = g.tensors["blk.0.attn_qkv.weight"]
    gg5 = bytes(g._mm[g.data_start+off:g.data_start+off+NB*176])
    ref_gg5 = g.tensor_f32("blk.0.attn_qkv.weight")[0].astype(np.float32)
    payload = x.tobytes() + p5_8 + p2_8 + p3_8 + gg5
    proc = subprocess.run([BIN], input=payload, capture_output=True)
    if proc.returncode != 0:
        print(proc.stderr.decode(errors="replace")); raise SystemExit(f"asm binary failed rc={proc.returncode}")
    raw = proc.stdout
    nf = K*4 + 24
    assert len(raw) == nf*4, f"got {len(raw)} bytes want {nf*4}"
    out = np.frombuffer(raw, dtype="<f4")
    d5, d2, d3, dg = out[0:K], out[K:2*K], out[2*K:3*K], out[3*K:4*K]
    m5v, m2v, m3v = out[4*K:4*K+8], out[4*K+8:4*K+16], out[4*K+16:4*K+24]
    r5 = dequant_q5_k(np.frombuffer(p5_8[:NB*176], dtype=np.uint8), K).astype(np.float32)
    r2 = dequant_q2_k(np.frombuffer(p2_8[:NB*84], dtype=np.uint8), K).astype(np.float32)
    r3 = dequant_q3_k(np.frombuffer(p3_8[:NB*110], dtype=np.uint8), K).astype(np.float32)
    def corr(a, b):
        a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
        return float(np.corrcoef(a, b)[0, 1])
    print("=== WS2 Q5_K/Q2_K/Q3_K asm kernel unit check ===")
    for name, got, ref in [("dequant_row_q5k synthetic", d5, r5), ("dequant_row_q2k synthetic", d2, r2),
                           ("dequant_row_q3k synthetic", d3, r3), ("dequant_row_q5k GGUF blk.0.attn_qkv row0", dg, ref_gg5)]:
        print(f"{name:44s} max_abs_diff={float(np.max(np.abs(got-ref))):.3e} corr={corr(got,ref):.6f}")
    # packer self-check: synthetic pack -> dequant corr vs source floats (sanity of packers themselves)
    for name, w, ref in [("Q5_K packer", w5, dequant_q5_k(np.frombuffer(p5, dtype=np.uint8), K).reshape(NB,256)),
                         ("Q2_K packer", w2, dequant_q2_k(np.frombuffer(p2, dtype=np.uint8), K).reshape(NB,256)),
                         ("Q3_K packer", w3, dequant_q3_k(np.frombuffer(p3, dtype=np.uint8), K).reshape(NB,256))]:
        print(f"{name:44s} corr(packed-dequant vs source)={corr(ref, w):.6f}")
    x64 = x.astype(np.float64)
    for name, mv, packed, blk, fn in [("matmul_q5k_range", m5v, p5_8, 176, dequant_q5_k),
                                      ("matmul_q2k_range", m2v, p2_8, 84, dequant_q2_k),
                                      ("matmul_q3k_range", m3v, p3_8, 110, dequant_q3_k)]:
        e0 = e8 = 0.0
        for r in range(8):
            ref = float(fn(np.frombuffer(packed[r*NB*blk:(r+1)*NB*blk], dtype=np.uint8), K).astype(np.float64) @ x64)
            err = abs(float(mv[r]) - ref)
            e8 = max(e8, err)
            if r == 0: e0 = err
        print(f"{name:44s} |asm-ref| row0={e0:.3e} 8-row max={e8:.3e}")
    e_d5 = float(np.max(np.abs(d5-r5))); e_d2 = float(np.max(np.abs(d2-r2))); e_d3 = float(np.max(np.abs(d3-r3)))
    e_dg = float(np.max(np.abs(dg-ref_gg5)))
    assert e_d5 < 1e-5 and e_d2 < 1e-5 and e_d3 < 1e-5 and e_dg < 1e-5, (e_d5, e_d2, e_d3, e_dg)
    print("K123 KERNEL UNIT CHECK PASSED")

if __name__ == "__main__":
    main()
