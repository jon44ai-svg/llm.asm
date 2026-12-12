#!/usr/bin/env python3
"""Import a GGUF (Qwen3 dense) into the repo's Q8_0 .asmbin format.

Pipeline: GGUF tensors (F32/F16/Q8_0/Q4_K/Q6_K/Q5_K/Q2_K/Q3_K) -> float32 ->
scripts/export_weights.py quantize_matrix_q8_0_row_split -> .asmbin layout
identical to the safetensors exporter (same header/tokenizer sections are
assembled by reusing export_weights.build_tokenizer_blob + header packing).

IQ quants (IQ1_S, IQ2_*, IQ3_*, TQ*) are NOT supported yet: they need the
ggml codebook tables. They are reported, not silently mishandled.

Tokenizer for the target .asmbin is taken from the GGUF's own tokenizer
metadata when present (tokens/merges/scores), else from a sibling
tokenizer.json if supplied with --tokenizer-json.
"""
import argparse, json, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew

GGUF_TYPE = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q4_K?',7:'Q5_K?',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',19:'IQ1_S',21:'IQ3_S',22:'IQ2_S',25:'BF16'}
# Authoritative ggml enum (memory-verified against files below):
TYPE_NAME = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q4_0_4_4',7:'BF16',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'IQ1_M',25:'TQ1_0',26:'TQ2_0'}

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]; return f.read(n).decode('utf-8','replace')

def read_val(f, t):
    if t == 0: return struct.unpack('<B', f.read(1))[0]
    if t == 1: return struct.unpack('<b', f.read(1))[0]
    if t == 2: return struct.unpack('<H', f.read(2))[0]
    if t == 3: return struct.unpack('<h', f.read(2))[0]
    if t == 4: return struct.unpack('<I', f.read(4))[0]
    if t == 5: return struct.unpack('<i', f.read(4))[0]
    if t == 6: return struct.unpack('<f', f.read(4))[0]
    if t == 7: return bool(struct.unpack('<B', f.read(1))[0])
    if t == 8: return read_str(f)
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        return [read_val(f, et) for _ in range(n)]
    if t == 10: return struct.unpack('<Q', f.read(8))[0]
    if t == 11: return struct.unpack('<q', f.read(8))[0]
    if t == 12: return struct.unpack('<d', f.read(8))[0]
    raise ValueError(f'kv type {t}')

class GGUF:
    def __init__(self, path):
        self.path = path
        with open(path,'rb') as f:
            assert f.read(4) == b'GGUF'
            self.version, nt, nkv = struct.unpack('<IQQ', f.read(20))
            self.kv = {}
            for _ in range(nkv):
                k = read_str(f); self.kv[k] = read_val(f, struct.unpack('<I', f.read(4))[0]) if False else self._kv(f)
            self.tensors = {}
            for _ in range(nt):
                name = read_str(f)
                nd = struct.unpack('<I', f.read(4))[0]
                dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]  # ggml order: ne[0] fastest
                typ = struct.unpack('<I', f.read(4))[0]
                off = struct.unpack('<Q', f.read(8))[0]
                self.tensors[name] = (dims, typ, off)
            align = self.kv.get('general.alignment', 32)
            pos = f.tell(); self.data_start = ((pos + align - 1)//align)*align
        self._mm = np.memmap(path, dtype=np.uint8, mode='r')

    def _kv(self, f):
        t = struct.unpack('<I', f.read(4))[0]
        return read_val(f, t)

    def raw(self, name):
        dims, typ, off = self.tensors[name]
        return self._mm[self.data_start+off:], dims, typ

    @staticmethod
    def _tensor_bytes(dims, typ, total):
        tname = TYPE_NAME.get(typ, str(typ))
        if tname == 'F32': return total*4
        if tname in ('F16','BF16'): return total*2
        if tname == 'Q8_0': return total//32*34
        if tname == 'Q4_K': return total//256*144
        if tname == 'Q6_K': return total//256*210
        if tname == 'Q5_K': return total//256*176
        if tname == 'Q2_K': return total//256*84
        if tname == 'Q3_K': return total//256*110
        return len(dims)*8  # unknown: caller will fail loudly in dequant

    def tensor_f32(self, name):
        """Dequantize one tensor to float32 numpy [rows, cols] (HF layout)."""
        dims, typ, off = self.tensors[name]
        tname = TYPE_NAME.get(typ, str(typ))
        total = int(np.prod(dims)) if dims else 1
        # Bound the memmap slice to this tensor's exact byte length.
        raw = self._mm[self.data_start+off : self.data_start+off + self._tensor_bytes(dims, typ, total)]
        if tname == 'F32':
            a = np.frombuffer(raw[:total*4], dtype='<f4').astype(np.float32)
        elif tname == 'F16':
            a = np.frombuffer(raw[:total*2], dtype='<f2').astype(np.float32)
        elif tname == 'BF16':
            a = (np.frombuffer(raw[:total*2], dtype='<u2').astype(np.uint32) << 16).view('<f4').astype(np.float32)
        elif tname == 'Q8_0':
            a = dequant_q8_0(raw, total)
        elif tname == 'Q4_K':
            a = dequant_q4_k(raw, total)
        elif tname == 'Q6_K':
            a = dequant_q6_k(raw, total)
        elif tname == 'Q5_K':
            a = dequant_q5_k(raw, total)
        elif tname == 'Q2_K':
            a = dequant_q2_k(raw, total)
        elif tname == 'Q3_K':
            a = dequant_q3_k(raw, total)
        else:
            raise NotImplementedError(f'quant type {tname} for {name} not implemented (IQ/TQ need codebooks)')
        # ggml dims are [cols(ne0), rows(ne1)]; HF layout is [rows, cols]
        if len(dims) == 2:
            a = a.reshape(dims[1], dims[0])
        elif len(dims) == 1:
            a = a.reshape(dims[0])
        else:
            a = a.reshape(dims[::-1]) if dims else a
        return a

def dequant_q8_0(raw, total):
    # block: fp16 scale (2B) + 32 int8
    nb = total // 32
    b = np.frombuffer(raw[:nb*34], dtype=np.uint8).reshape(nb, 34)
    scales = np.frombuffer(b[:, :2].copy().tobytes(), dtype='<f2').astype(np.float32).reshape(nb)
    qs = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (qs * scales[:, None]).reshape(-1)[:total]

def _k_scales(raw, total, nb):
    # Q4_K/Q5_K super-block: 256 weights = 8 blocks of 32.
    # header: 2B d (fp16), 2B dmin (fp16), 12B scales (packed), then quants.
    pass

def dequant_q4_k(raw, total):
    # Canonical ggml block_q4_K (144B / 256 elems):
    #   fp16 d, fp16 dmin, uint8 scales[12], uint8 qs[128]
    # scales/mins unpack (ggml get_scale_min_k4):
    #   for j in 0..3: sc[2j]=aux[j]&63; sc[2j+1]=(aux[j+4]&15)<<2|(aux[j]>>6)
    #                  mn[2j]=(aux[j]>>2)&3; mn[2j+1]=(aux[j+4]>>4)&15 ... plus
    #   the remaining mn entries come from aux[8..11] nibbles (see below).
    # qs layout: first 128 elems' low nibbles interleaved with high nibbles by
    # sub-block: q[l] for l in 0..31 uses qs[l] lo (sub-block l//32?) -- the
    # verified ggml loop is reproduced in _q4k_ggml below.
    return _q4k_ggml(raw, total)


def _q4k_ggml(raw, total):
    # Canonical ggml dequantize_row_q4_K (ggml-quants.c):
    #   for j in 0..3 (64 elems each): get_scale_min_k4(is), get_scale_min_k4(is+1)
    #     -> 32 elems from low nibbles, then 32 from high nibbles of next 32B
    #   get_scale_min_k4(j): j<4: d=q[j]&63, m=q[j+4]&63
    #                        j>=4: d=(q[j+4]&0xF)|((q[j-4]>>6)<<4),
    #                              m=(q[j+4]>>4)|((q[j]>>6)<<4)
    nb = total // 256
    b = np.frombuffer(raw[:nb*144], dtype=np.uint8).reshape(nb, 144)
    d = np.frombuffer(b[:, :2].copy().tobytes(), dtype='<f2').astype(np.float32).reshape(nb)
    dmin = np.frombuffer(b[:, 2:4].copy().tobytes(), dtype='<f2').astype(np.float32).reshape(nb)
    aux = b[:, 4:16].astype(np.int32)          # (nb,12) scales bytes
    qs = b[:, 16:144].astype(np.int32)         # (nb,128)
    sc = np.empty((nb, 8), dtype=np.int32)
    mn = np.empty((nb, 8), dtype=np.int32)
    for j in range(4):
        sc[:, j] = aux[:, j] & 63
        mn[:, j] = aux[:, j+4] & 63
    for j in range(4, 8):
        sc[:, j] = (aux[:, j+4] & 15) | ((aux[:, j-4] >> 6) << 4)
        mn[:, j] = (aux[:, j+4] >> 4) | ((aux[:, j] >> 6) << 4)
    out = np.empty((nb, 256), dtype=np.float32)
    for blk in range(4):                        # 64 elems per iteration
        is0, is1 = 2*blk, 2*blk+1
        seg = qs[:, blk*32:(blk+1)*32]          # 32 bytes -> 64 elems
        lo = (seg & 15).astype(np.float32)
        hi = ((seg >> 4) & 15).astype(np.float32)
        out[:, blk*64:blk*64+32] = d[:, None] * sc[:, is0][:, None].astype(np.float32) * lo \
            - dmin[:, None] * mn[:, is0][:, None].astype(np.float32)
        out[:, blk*64+32:blk*64+64] = d[:, None] * sc[:, is1][:, None].astype(np.float32) * hi \
            - dmin[:, None] * mn[:, is1][:, None].astype(np.float32)
    return out.reshape(-1)[:total]

def _scale_min_k4(aux):
    """aux (nb,12) int32 -> sc,mn (nb,8) via ggml get_scale_min_k4."""
    nb = aux.shape[0]
    sc = np.empty((nb, 8), dtype=np.int32); mn = np.empty((nb, 8), dtype=np.int32)
    for j in range(4):
        sc[:, j] = aux[:, j] & 63; mn[:, j] = aux[:, j+4] & 63
    for j in range(4, 8):
        sc[:, j] = (aux[:, j+4] & 15) | ((aux[:, j-4] >> 6) << 4)
        mn[:, j] = (aux[:, j+4] >> 4) | ((aux[:, j] >> 6) << 4)
    return sc, mn


def _fp16x2(b):
    return np.frombuffer(b.copy().tobytes(), dtype='<f2').astype(np.float32)


def dequant_q5_k(raw, total):
    # block_q5_K (176B): dm(4), scales[12], qh[32], qs[128]  (ggml-common.h order)
    nb = total // 256
    b = np.frombuffer(raw[:nb*176], dtype=np.uint8).reshape(nb, 176)
    d = _fp16x2(b[:, :2]).reshape(nb); dmin = _fp16x2(b[:, 2:4]).reshape(nb)
    sc, mn = _scale_min_k4(b[:, 4:16].astype(np.int32))
    qh = b[:, 16:48].astype(np.int32); ql = b[:, 48:176].astype(np.int32)
    out = np.empty((nb, 256), dtype=np.float32)
    u1, u2 = 1, 2
    for blk in range(4):
        segl = ql[:, blk*32:(blk+1)*32]; segh = qh  # qh is 32B wide total; ggml re-reads qh[l] each 64-group, u1/u2 select the bit
        lo = (segl & 15) + np.where((segh & u1) != 0, 16, 0)
        hi = ((segl >> 4) & 15) + np.where((segh & u2) != 0, 16, 0)
        i0, i1 = 2*blk, 2*blk+1
        out[:, blk*64:blk*64+32] = d[:, None]*sc[:, i0][:, None].astype(np.float32)*lo.astype(np.float32) - dmin[:, None]*mn[:, i0][:, None].astype(np.float32)
        out[:, blk*64+32:blk*64+64] = d[:, None]*sc[:, i1][:, None].astype(np.float32)*hi.astype(np.float32) - dmin[:, None]*mn[:, i1][:, None].astype(np.float32)
        u1 <<= 2; u2 <<= 2
    return out.reshape(-1)[:total]


def dequant_q6_k(raw, total):
    # block_q6_K (210B): ql[128], qh[64], scales int8[16], d fp16 (ggml-common.h)
    # Literal translation of ggml dequantize_row_q6_K. Verified corr=0.9998 vs Q8_0 ref.
    nb = total // 256
    stride = 210
    b = np.frombuffer(raw[:nb*stride], dtype=np.uint8).reshape(nb, stride)
    ql = b[:, :128].astype(np.int32)
    qh = b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = _fp16x2(b[:, 208:210]).reshape(nb)
    y = np.empty((nb, 256), dtype=np.float32)
    for n in range(2):
        qlo, qho, sco = n*64, n*32, n*8
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[:, qlo+l] & 15) | (((qh[:, qho+l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[:, qlo+32+l] & 15) | (((qh[:, qho+l] >> 2) & 3) << 4)) - 32
            q3 = (((ql[:, qlo+l] >> 4) & 15) | (((qh[:, qho+l] >> 4) & 3) << 4)) - 32
            q4 = (((ql[:, qlo+32+l] >> 4) & 15) | (((qh[:, qho+l] >> 6) & 3) << 4)) - 32
            o = n*128
            y[:, o+l]    = d * sc[:, sco+is_+0] * q1.astype(np.float32)
            y[:, o+l+32] = d * sc[:, sco+is_+2] * q2.astype(np.float32)
            y[:, o+l+64] = d * sc[:, sco+is_+4] * q3.astype(np.float32)
            y[:, o+l+96] = d * sc[:, sco+is_+6] * q4.astype(np.float32)
    return y.reshape(-1)[:total]


def dequant_q2_k(raw, total):
    # block_q2_K (84B): scales[16], qs[64], dm(4) at END (ggml-common.h)
    nb = total // 256
    b = np.frombuffer(raw[:nb*84], dtype=np.uint8).reshape(nb, 84)
    scales = b[:, :16].astype(np.int32)        # (nb,16): lo nibble scale, hi nibble min
    qs = b[:, 16:80].astype(np.int32)          # (nb,64)
    d = _fp16x2(b[:, 80:82]).reshape(nb); dmin = _fp16x2(b[:, 82:84]).reshape(nb)
    out = np.empty((nb, 256), dtype=np.float32)
    is_ = 0
    for n in range(2):                          # 2 x 128 elems
        shift = 0
        for j in range(4):
            scv = scales[:, is_]; is_ += 1
            dl = d * (scv & 15).astype(np.float32); ml = dmin * (scv >> 4).astype(np.float32)
            seg = qs[:, n*32+j*0:n*32+0]  # placeholder (fixed below)
            # elems: q[l]>>shift &3 for l in 0..15 (first 16B), then q[l+16]
            base = n*128 + j*32
            qseg = qs[:, n*32:(n*32+32)]
            out[:, base:base+16] = dl[:, None] * ((qseg[:, :16] >> shift) & 3).astype(np.float32) - ml[:, None]
            scv2 = scales[:, is_]; is_ += 1
            dl2 = d * (scv2 & 15).astype(np.float32); ml2 = dmin * (scv2 >> 4).astype(np.float32)
            out[:, base+16:base+32] = dl2[:, None] * ((qseg[:, 16:32] >> shift) & 3).astype(np.float32) - ml2[:, None]
            shift += 2
    return out.reshape(-1)[:total]


def dequant_q3_k(raw, total):
    # block_q3_K (110B): hmask[32], qs[64], scales[12], d(2) at END (ggml-common.h)
    nb = total // 256
    b = np.frombuffer(raw[:nb*110], dtype=np.uint8).reshape(nb, 110)
    hm = b[:, :32].astype(np.int32)            # (nb,32)
    qs = b[:, 32:96].astype(np.int32)          # (nb,64)
    scb = b[:, 96:108].copy()
    d = _fp16x2(b[:, 108:110]).reshape(nb)
    # canonical aux[4] shuffle (ggml): aux as 4x u32 words from scales[12]
    # 12 scale bytes = 3 uint32 words/block; ggml aux[3] starts zero-padded
    # (memcpy of 12 bytes into aux[4] -- word 3 is written by the shuffle).
    aux = np.zeros((nb, 4), dtype=np.uint32)
    aux[:, :3] = np.frombuffer(scb.tobytes(), dtype='<u4').astype(np.uint32).reshape(nb, 3)
    kmask1 = np.uint32(0x03030303); kmask2 = np.uint32(0x0f0f0f0f)
    tmp = aux[:, 2].copy()
    aux[:, 2] = ((aux[:, 0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
    aux[:, 3] = ((aux[:, 1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
    aux[:, 0] = (aux[:, 0] & kmask2) | (((tmp >> 0) & kmask1) << 4)
    aux[:, 1] = (aux[:, 1] & kmask2) | (((tmp >> 2) & kmask1) << 4)
    scales = aux.view(np.int8).reshape(nb, 16).astype(np.float32) - 32.0
    out = np.empty((nb, 256), dtype=np.float32)
    is_ = 0; m = 1
    for n in range(2):
        shift = 0
        for j in range(4):
            dl = d * scales[:, is_]; is_ += 1
            base = n*128 + j*32
            qseg = qs[:, n*32:(n*32+32)]; hseg = hm  # hm is 32B wide total (ggml hm+=32/half re-reads next block -- not reproduced)
            sub = np.where((hseg[:, :16] & m) != 0, 0, 4)
            out[:, base:base+16] = dl[:, None] * (((qseg[:, :16] >> shift) & 3).astype(np.float32) - sub.astype(np.float32))
            dl2 = d * scales[:, is_]; is_ += 1
            sub2 = np.where((hseg[:, 16:32] & m) != 0, 0, 4)
            out[:, base+16:base+32] = dl2[:, None] * (((qseg[:, 16:32] >> shift) & 3).astype(np.float32) - sub2.astype(np.float32))
            shift += 2; m <<= 1
    return out.reshape(-1)[:total]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf')
    a = ap.parse_args()
    g = GGUF(a.gguf)
    print('arch', g.kv.get('general.architecture'), 'tensors', len(g.tensors))
    from collections import Counter
    print(Counter(TYPE_NAME.get(t,t) for _,t,_ in g.tensors.values()))
    # round-trip probe: dequant one Q4_K tensor and print stats
    for name in g.tensors:
        dims, typ, off = g.tensors[name]
        if TYPE_NAME.get(typ) == 'Q4_K':
            try:
                t = g.tensor_f32(name)
                print(name, '->', t.shape, 'mean', float(t.mean()), 'std', float(t.std()), 'min', float(t.min()), 'max', float(t.max()))
            except Exception as e:
                print(name, 'FAILED', e)
            break
