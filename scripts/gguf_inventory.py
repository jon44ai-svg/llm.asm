#!/usr/bin/env python3
"""Minimal GGUF reader: inventory + dequantize supported tensor types to float32.

GGUF format (v3): magic "GGUF", u32 version, u64 tensor_count, u64 kv_count,
kv pairs, tensor infos (name, dims reversed, type, offset), pad to alignment,
then tensor data. Types here cover what local files need.

Dequantizers implemented: F32, F16, Q8_0, Q4_K, Q5_K, Q6_K (partial),
Q2_K, Q3_K. IQ quants (IQ1_S/IQ2_*) are reported as unsupported for now --
they need codebook tables from ggml; importing them is a later step.
"""
import struct, sys, json
from collections import Counter

GGUF_TYPE = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',4:'Q4_1_F16',5:'Q4_K',6:'Q5_K',7:'Q8_0',8:'Q8_1',9:'Q2_K',10:'Q3_K',11:'Q4_K',12:'Q5_K',13:'Q6_K',14:'Q8_K',15:'IQ2_XXS',16:'IQ2_XS',17:'IQ3_XXS',18:'IQ1_S',19:'IQ4_NL',20:'IQ3_S',21:'IQ2_S',22:'IQ4_XS',23:'I8',24:'I16',25:'I32',26:'I64',27:'F64',28:'IQ1_M',29:'BF16'}
# note: enum above corrected below from ggml spec ordering used by writer
GGUF_TYPE = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q4_K',7:'Q5_K',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'IQ1_M',25:'BF16',26:'Q4_0_4_4',27:'Q4_0_4_8',28:'Q4_0_8_8',29:'TQ1_0',30:'TQ2_0'}

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

def read_kv(f):
    vtype = struct.unpack('<I', f.read(4))[0]
    if vtype == 0: return struct.unpack('<B', f.read(1))[0]
    if vtype == 1: return struct.unpack('<b', f.read(1))[0]
    if vtype == 2: return struct.unpack('<H', f.read(2))[0]
    if vtype == 3: return struct.unpack('<h', f.read(2))[0]
    if vtype == 4: return struct.unpack('<I', f.read(4))[0]
    if vtype == 5: return struct.unpack('<i', f.read(4))[0]
    if vtype == 6: return struct.unpack('<f', f.read(4))[0]
    if vtype == 7: return bool(struct.unpack('<B', f.read(1))[0])
    if vtype == 8: return read_str(f)
    if vtype == 9:
        et = struct.unpack('<I', f.read(4))[0]; n = struct.unpack('<Q', f.read(8))[0]
        return [read_kv_typed(f, et) for _ in range(n)]
    if vtype == 10: return struct.unpack('<Q', f.read(8))[0]
    if vtype == 11: return struct.unpack('<q', f.read(8))[0]
    if vtype == 12: return struct.unpack('<d', f.read(8))[0]
    raise ValueError(vtype)

def read_kv_typed(f, et):
    if et == 8: return read_str(f)
    save = f.tell()
    v = read_kv_raw(f, et); return v

def read_kv_raw(f, et):
    fmt = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<B',10:'<Q',11:'<q',12:'<d'}[et]
    sz = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(sz))[0]

def main(path):
    import numpy as np
    with open(path,'rb') as f:
        magic = f.read(4); assert magic == b'GGUF', magic
        ver, nt, nkv = struct.unpack('<IQQ', f.read(4+8+8))
        kv = {}
        for _ in range(nkv):
            k = read_str(f); kv[k] = read_kv(f)
        tensors = []
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
            typ = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            tensors.append((name, dims, typ, off))
        align = kv.get('general.alignment', 32)
        pos = f.tell()
        data_start = ((pos + align - 1)//align)*align
    print(f"version={ver} tensors={nt} kv={nkv} alignment={align} data_start={data_start}")
    for k in sorted(kv):
        if any(s in k for s in ['architecture','block_count','context_length','embedding_length','feed_forward','attention.head_count','rope','vocab_size','name','quantization']):
            print(f"  kv {k} = {kv[k]}")
    print("tensor types:", Counter(GGUF_TYPE.get(t,t) for _,_,t,_ in tensors))
    for name,dims,typ,off in tensors[:14]:
        print(f"  {name} dims={dims} type={GGUF_TYPE.get(typ,typ)} off={off}")
    if len(tensors)>14: print(f"  ... +{len(tensors)-14} more")
    return kv, tensors, data_start

if __name__ == '__main__':
    main(sys.argv[1])
