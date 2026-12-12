# WS3 IQ/TQ probe report — Python dequantizer oracle (Wave 1)

Date: 2026-12-12. Worktree: `ws3-iq`. Deliverable: `scripts/gguf_iq_probe.py`
(new file only; `scripts/gguf_import.py` untouched, reused read-only via
`import gguf_import`). No asm, no benchmarks in this wave (per plan).

## 1. Sources (primary, ggml-org/llama.cpp)

Fetched 2026-12-12 from `master` @ commit
`1f48d0c2dfbd2677bfd728649b71ef49e93afa80` (verified via GitHub API):

| Artifact | URL | Used for |
|---|---|---|
| `ggml/src/ggml-common.h` | https://raw.githubusercontent.com/ggml-org/llama.cpp/1f48d0c2dfbd2677bfd728649b71ef49e93afa80/ggml/src/ggml-common.h | `iq2xxs_grid[256]`, `iq2xs_grid[512]`, `iq3xxs_grid[256]`, `iq3s_grid[512]`, `iq1s_grid[2048]`, `kmask_iq2xs[8]`, `ksigns_iq2xs[128]`, block structs, `IQ1S_DELTA=0.125` |
| `ggml/src/ggml-quants.c` | https://raw.githubusercontent.com/ggml-org/llama.cpp/1f48d0c2dfbd2677bfd728649b71ef49e93afa80/ggml/src/ggml-quants.c | `dequantize_row_iq2_xxs/iq2_xs/iq3_xxs/iq3_s/iq1_s/tq1_0/tq2_0`; `quantize_row_tq1_0_ref/tq2_0_ref`; IQ quantizer packings cross-checked |
| `ggml/include/ggml.h` | https://raw.githubusercontent.com/ggml-org/llama.cpp/1f48d0c2dfbd2677bfd728649b71ef49e93afa80/ggml/include/ggml.h | type ids: IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ1_S=19, IQ3_S=21, TQ1_0=34, TQ2_0=35 |

All codebook integer tables in the probe are verbatim copies (extracted
programmatically from the fetched header; counts verified: 256/512/256/512/
2048/128/8). Float grids are the little-endian byte view of each entry,
mirroring the C `(const uint8_t *)(grid+idx)` cast (IQ1_S: `(const int8_t*)`).

**Divergence found (affects any future importer):** `gguf_import.TYPE_NAME`
stale vs upstream — it maps 24→IQ1_M, 25→BF16, 26→TQ2_0, whereas upstream
ggml.h has 24=I8, 30=BF16, 34=TQ1_0, 35=TQ2_0. The probe uses its own
upstream map for IQ/TQ ids; container parsing is unaffected. Fix the map in
`gguf_import.py` before merging IQ support there (not done here: WS3 owns
new files only).

## 2. Block / codebook / scale layout (QK_K=256 everywhere)

| Type | Block | bpw | Layout | Codebook | Scale(s) |
|---|---|---|---|---|---|
| IQ1_S (19) | 50 B | 1.5625 | fp16 d; qs u8[32]; qh u16[8] | iq1s_grid 2048×8 int8 {-1,0,1}+delta | dl per 32 = d·(2·((qh>>12)&7)+1); delta=∓0.125 by qh bit15; idx=qs\|((qh>>3l)&7)<<8 |
| IQ2_XXS (16) | 66 B | 2.0625 | fp16 d; qs u16[32] | iq2xxs_grid 256×8 u8 {8,25,43} | db per 32 = d·(0.5+idx28..31)·0.25; signs via ksigns_iq2xs[(aux32[1]>>7l)&127] |
| IQ2_XS (17) | 74 B | 2.3125 | fp16 d; qs u16[32] (idx9\|sign<<9); scales u8[8] | iq2xs_grid 512×8 u8 {8,25,43} | db per 16 = d·(0.5+nibble)·0.25 (lo=groups0,1 hi=2,3) |
| IQ3_XXS (18) | 98 B | 3.0625 | fp16 d; qs u8[96] (64 grid + 32 scales/signs u32) | iq3xxs_grid 256×4 u8 {4,12,20,28,36,44,52,62} | db per 32 = d·(0.5+idx28..31)·0.5; signs per group-of-8 |
| IQ3_S (21) | 110 B | 3.4375 | fp16 d; qs u8[64]; qh u8[8]; signs u8[32]; scales u8[4] | iq3s_grid 512×4 u8 {1,3,5,7,9,11,13,15} | db per 32 = d·(1+2·nibble) (lo=first32 hi=next32 of each 64); idx9 = qs\|qh-bit8 |
| TQ1_0 (34) | 54 B | 1.6875 | qs u8[48]; qh u8[4]; fp16 d at END | none — ternary via pow3 demux ((q·3)>>8) | single d = amax; levels {-1,0,1}·d |
| TQ2_0 (35) | 66 B | 2.0625 | qs u8[64]; fp16 d at END | none — ternary 2 bits/elem | single d = amax; levels {-1,0,1}·d |

IQ dequantized value: `db · grid[j] · (±1)` (sign bit j of ksigns byte),
except IQ1_S: `dl · (grid[j] + delta)` (no separate sign path).

## 3. Verification — SYNTHETIC (no real IQ/TQ file locally)

`ls models/gguf/` (main checkout, read-only): 10 files, all Q4_K_M except
`Qwen3-0.6B-Q8_0.gguf`. **No IQ/TQ file exists locally**, so per plan the
verification is a clearly-labelled SYNTHETIC round-trip: own greedy
quantizers (probe file, `--selftest`) → probe dequantizers. TQ quantizers
reproduce ggml's C reference quantizers in effect; IQ quantizers are own
code (parity-even sign fix + two-pass scale-normalized grid search + LSQ
sub-scales — honest limits §5). Real mode (`gguf_iq_probe.py FILE.gguf
[--ref-file REF.gguf]`) dequantizes ≥3 tensors/type and corr-vs-ref when a
float reference is supplied; run on `Qwen3-0.6B-Q4_K_M.gguf` it correctly
reports zero IQ/TQ tensors.

Self-test fixture (seed 20261212, 16×256: N(0,0.05) + ×6 outlier row +
zero row + sparse spikes), `--selftest`:

| Type | corr | max_err | rmse | notes |
|---|---|---|---|---|
| IQ2_XXS | 0.9171 | 0.3406 | 0.0348 | greedy search ceiling, see §5 |
| IQ2_XS | 0.9346 | 0.2929 | 0.0311 | |
| IQ3_XXS | 0.9283 | 0.3628 | 0.0325 | |
| IQ3_S | 0.9328 | 0.3577 | 0.0315 | |
| IQ1_S | 0.8484 | 0.3925 | 0.0463 | delta=+0.125 only |
| TQ1_0 | 0.7370 | 0.4107 | 0.0667 | repack byte-identical ✓ |
| TQ2_0 | 0.7370 | 0.4107 | 0.0667 | repack byte-identical ✓ (same ternary levels) |

Clean-Gaussian fixture (32×256, seed 7): IQ2_XXS 0.9245, IQ2_XS 0.9396,
IQ3_XXS 0.9330, IQ3_S 0.9393, IQ1_S 0.8575, TQ1_0/TQ2_0 0.7052.
These corrs measure **synthetic-quantizer quality, not dequantizer
correctness** (a wrong dequantizer would garble packing order and score
far lower; TQ byte-identical repack + scale-linearity/zero-block/constant-
block/delta-flip structural probes all pass exactly). The plan's corr>0.99
gate is a *real-file vs float-ref* gate and remains **open** until an IQ
GGUF is present locally — see §6.

## 4. Asm matvec cost model (for Wave-2 planning; no kernel written)

Per 256 weights, decode matvec (activation scalar×weight sum):
- **TQ2_0**: cheapest IQ-family kernel. 64 B payload, 2-bit unpack +
  ternary select (±d/0). ~1 table-free select per elem; no codebook reads.
- **TQ1_0**: 48+4 B payload but base-3 demux (multiply-shift per byte
  yields 5 elems) — division-free but awkward vectorization; expect
  scalar-ish unpack unless AVX2 gathers are used.
- **IQ2_XXS/IQ2_XS**: grid lookup per 8 elems (256/512-entry u8 tables,
  fits L1) + sign-byte XOR-select. Vectorizable as byte-gather +
  sub-scale broadcast; ~2× TQ2_0 flops/elem.
- **IQ3_XXS/IQ3_S**: 4-elem grids (32-bit entries), two lookups per 8;
  IQ3_S adds qh bit assembly. Similar cost to IQ2 family.
- **IQ1_S**: 2048-entry int8 grid (2 KiB, L1-resident), ternary+delta —
  cheap arithmetically, but the 11-bit index assembly per group of 8
  dominates; expect gather-bound.

Memory-bound decode means bpw dominates tok/s at 0.6B scale until kernel
unpack exceeds ~2 bytes/elem-cycle. All IQ types beat Q4_K (144 B/256)
on bytes moved (50–110 B/256); TQ1_0 (54 B) ≈ IQ1_S (50 B) cheapest.

## 5. Honest limits

1. **Synthetic only.** No real IQ/TQ GGUF was available; packings are
   proven by (a) literal translation of ggml `dequantize_row_*`, (b)
   cross-reading ggml quantizer packings, (c) round-trip + structural
   probes. A byte-exact check against llama.cpp's own quantizer output
   (or a real file) is still required before any asm kernel trusts this.
2. Greedy quantizer ≠ ggml optimal neighbour search; corrs above are
   ceilings of the *fixture*, not of the formats.
3. IQ1_S synthetic exercises delta=+0.125 only (bit15 branch proven
   structurally: uniform −2·dl·0.125 shift on flip).
4. `gguf_import.TYPE_NAME` staleness (§1) must be fixed upstream of any
   merge of IQ support into the importer/exporter.

## 6. Go / no-go for Wave 2

**GO (conditional) for a Wave-2 IQ/TQ asm kernel**, gated on:
(1) obtain one real IQ GGUF (e.g. any `iq3_s`/`iq2_xs`/`tq1_0` build of a
local model) and pass the real-mode corr>0.99 vs Q8_0/F32 ref check in
this probe; (2) fix `gguf_import.TYPE_NAME` ids (34/35, BF16=30) in the
importer; (3) freeze block-byte accounting (this report §2) into the v3
tag scheme. Cheapest first kernel target: **IQ2_XS or IQ3_S** (best
quality/byte among plausible user-facing quants; moderate unpack cost);
TQ2_0 only if ternary quality is ever wanted. No asm written in Wave 1,
per plan.
