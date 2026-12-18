# Q4_K INT8 kernel design (WS28 PREP — design only, not implemented)

Status: **design sketch**. Companion: `q4k-int8-patch-sketch.diff` (same
directory, not applied). No kernel code in `shared/matmul.asm` was changed by
this task.

## Context and measured baseline

- Current shipped path: `matmul_q4k_range` (`shared/matmul.asm:1000`) uses
  FP32 activations. Rationale at `shared/matmul.asm:813-822`: Q4_K weights are
  unsigned 4-bit with an affine offset, so INT8 activations were assumed to
  need **two** integer matmuls per sub-block (one for `q`, one for the
  correction term), plus nibble unpack to int8 lanes.
- Measured (4 threads, Qwen3-0.6B): **Q4_K decode 10.30 tok/s** vs
  **Q8_0 decode 32.15 tok/s** (see also `native-q4k-report.md`: 11.82 vs
  35.17 tok/s medians on the WS1 build — same ~3× gap). llama.cpp Q4_K_M
  runs 15.2 tok/s by paying for the dual integer matmul.
- This design removes the second matmul algebraically (section 1), so Q4_K
  costs **one** `vpmaddubsw`/`vpmaddwd` chain per sub-block — the same chain
  shape the FAST_Q8 Q8_0 kernel already uses (`INT8_1ROW_4BLK`,
  `shared/matmul.asm:227-270`) — plus one scalar correction term.

## 1. The math: one integer chain + scalar correction

Q4_K per sub-block `j` (32 consecutive elements, `q_i ∈ [0,15]` unsigned):

```
w_i = d·sc_j·q_i − dmin·mn_j          (d, dmin: block fp16; sc_j, mn_j: 6-bit ints)
```

FAST_Q8 activations (`quantize_x_q8_0`, `shared/matmul.asm:137`): per
32-element block, `x_i ≈ sx_j · xi_i` with `xi_i ∈ [−127,127]` int8 (`q8_xq`)
and `sx_j = max_abs_j/127` (`q8_xs`). **Alignment is exact**: a Q4_K
sub-block is 32 consecutive elements and a Q8_0 quant block is 32 consecutive
elements, so sub-block `j` pairs with quant block `j` one-to-one. No
re-blocking is needed.

Per-sub-block dot product:

```
acc_j = Σ_i x_i·w_i
      = Σ_i (sx_j·xi_i)(d·sc_j·q_i − dmin·mn_j)
      = sx_j·d·sc_j · Σ_i xi_i·q_i   −   sx_j·dmin·mn_j · Σ_i xi_i
        └──────────────┬────────────┘     └──────────────┬──────────────┘
              P_j = Σ xi·q  (integer)         S_j = Σ xi  (integer)
```

Key observation: **`S_j` depends only on the activations, not on the row.**
It is computed once per matmul call (O(K) work, once), shared across all `M`
rows, and stored as one int32 per 32-block (`q8_xsum`, section 2.4). The
correction term `−sx_j·dmin·mn_j·S_j` is then a **scalar** per sub-block per
row (one scalar FMA), not a second vector matmul.

```
acc_j = sx_j · ( d·sc_j·P_j  −  dmin·mn_j·S_j )
```

- `P_j` is the only vector-integer work: one `vpmaddubsw` + one `vpmaddwd`
  per 32 weights, drained to FP32 exactly like the Q8_0 kernel
  (`vcvtdq2ps` + `vfmadd231ps` into FP32 accumulators).
- Total per row: `out = Σ_j sx_j·(d·sc_j·P_j) − Σ_j sx_j·dmin·mn_j·S_j`.
  The first sum rides the vector FP32 accumulators; the second is one scalar
  accumulator (`xmm` low) added after horizontal reduction.
- This is the optimization the FP32 path's rationale (`matmul.asm:815-816`)
  missed: it priced the correction term as a second *matmul*, when factoring
  `mn_j` out of the sum makes it a precomputed *activation sum* instead.

Rejected alternative — bias activations unsigned (`xi+128`) so both operands
are unsigned bytes: then `Σ(xi+128)q = P_j + 128·Σq`, and `Σq` is a
weight-side sum that is **not** precomputable per matmul call (it changes per
row), forcing the second madd chain — precisely the dual-matmul cost
llama.cpp pays. The signed-`xi` operand order below avoids it for free.

## 2. Kernel structure

New entry point `matmul_q4k_i8_range(W, x, out, K, r0, r1)` — same signature
as `matmul_q4k_range`/`matmul_q8_0_range` (`x` unused under FAST_Q8; `q8_xq`
is the activation source). Guarded `%if FAST_Q8`. Threading split is
unchanged: row ranges from `tp_matmul_kquant` (ceil(M/N) slices) are passed
through identically; only the kind-1 dispatch target changes (section 4,
patch sketch hunk 2).

### 2.1 Unpack order and lane pairing

Q4_K block (144 B / 256 elems, `matmul.asm:824-829`): `d` fp16 @0, `dmin`
fp16 @2, `aux[12]` @4, `qs[128]` @16. For `blk64 b ∈ 0..3`, byte `qs[b·32+l]`
(`l ∈ 0..31`) holds **lo nibble = elem `b·64+l`** (sub-block `2b`) and
**hi nibble = elem `b·64+32+l`** (sub-block `2b+1`).

Per sub-block we need 32 unsigned bytes `q[0..15]` lane-aligned with
`q8_xq[block·32 .. block·32+31]` (linear byte order, as written by
`quantize_x_q8_0` after its `vpermd` fixup). From one 32-byte packed load
`P = [qs[b·32] .. qs[b·32+31]]`:

- **lo sub-block:** `q_lo = vpand(P, 0x0F…)` — 1 instruction. The hi nibbles
  are masked off; lane `l` holds elem `l`'s `q`. ✔
- **hi sub-block:** `q_hi = vpand(vpsrlw(P, 4), 0x0F…)` — 2 instructions.
  Proof: word `i` of `P` is bytes `p_{2i} | p_{2i+1}<<8`. `vpsrlw 4` puts
  `p_{2i}>>4` in the low byte's low nibble but contaminates its high nibble
  with `p_{2i+1}&0xF`; the following `vpand 0x0F` discards exactly the
  contamination, leaving `q_hi` for elem `2i` (and symmetrically `2i+1`;
  the top word's garbage bits are zero beyond bit 15 and are masked anyway).
  ✔

No shuffles are needed at all — cheaper than the FP32 path's widening
sequence, and no cross-lane permute (contrast `quantize_x_q8_0`'s pack).
Constant: byte mask `0x0F×32` (`kq_mask0f8`). Note the existing
`kq_mask15` (`dw 15` per word, `matmul.asm:875`) is **not** usable here: its
high byte per word is `0x00`, which would zero odd lanes.

Per 32 weights the vector body is then:

```
vmovdqu    ymm_q, [qs + b*32]          ; packed (shared lo/hi — see TODO)
vpand      ymm_q, ymm_q, [kq_mask0f8]  ; lo: q bytes 0..15      (hi: vpsrlw+vpand)
vmovdqa    ymm_x, [q8_xq + xoff]       ; xi bytes, linear order
vpmaddubsw ymm_p, ymm_q, ymm_x         ; unsigned q × signed xi  (see 2.2)
vpmaddwd   ymm_p, ymm_p, ymm_one16     ; → 8× int32 partial sums (4 products each)
vcvtdq2ps  ymm_p, ymm_p
vfmadd231ps ymm_acc, ymm_p, ymm_coefP  ; coefP = broadcast(sx·d·sc_j)
```

### 2.2 Operand order and sign handling (`vpmaddubsw`)

`vpmaddubsw dst, src1, src2` multiplies **unsigned** bytes in `src1` by
**signed** bytes in `src2`, pairwise-summing adjacent products into int16.

- `src1 = q` (unsigned 0..15) — native fit, no transformation.
- `src2 = xi` (signed −127..127) — native fit, no transformation.

So the call is `vpmaddubsw ymm_p, ymm_q, ymm_xi` directly. This is cheaper
than the Q8_0 kernel's arrangement (`vpabsb` on `x` + `vpsignb` on `w`,
2 extra instructions per block, `matmul.asm:234-239`): there both operands
are signed, here one operand is *born* unsigned, so the abs/sign pair
disappears entirely. There is also no `−128` asymmetry hazard: `q ≥ 0`
trivially, and the quantizer clamps `xi ≥ −127` (`vpmaxsb`, `matmul.asm:206`).

### 2.3 Accumulation, coefficients, reduction

Mirror the legacy kernel's register story (`matmul.asm:1019-1145`):

- Outer: rows (`rbp` = row base, `r15` = block ptr, stride
  `(K/256)·144`). Middle: 256-blocks. Inner: sub-blocks `j = 0..7` via the
  existing scalar helper `q4k_sc_mn` (`matmul.asm:845`, input `rbx=aux`,
  `ecx=j`, output `r9d=sc`, `r10d=mn`) — reused verbatim in v1.
- Per sub-block scalar coefficients (same scalar style as legacy lines
  1042-1047, plus `sx`):
  - `coefP = d·sc_j·sx_j` → `vbroadcastss` → `vfmadd231ps` into the FP32
    accumulator(s). `d` is converted once per 256-block (fp16→fp32, as legacy
    lines 1031-1036).
  - Correction: scalar accumulator `corr` (xmm low) with
    `corr += S_j · (−dmin·mn_j·sx_j)` via `vcvtsi2ss` (from `q8_xsum[j]`
    int32 memory) + `vfnmadd231ss` (or mul by negated coefficient). 2–3
    scalar instructions per sub-block.
- Accumulators: v1 sketch uses one FP32 vector accumulator + scalar `corr`
  for readability (TODO: rotate 4 accumulators by `j&3`, as legacy does with
  ymm14/15/12/13, to hide the `maddubs→maddwd→cvtdq→fma` latency chain).
  Semantics are rotation-invariant: lane partials are summed horizontally at
  row end in fixed order.
- Row reduction: horizontal-add the vector accumulator(s), `addss corr`,
  store — same shape as legacy `.mq4_red` (`matmul.asm:1131-1139`).
  Per-row result is independent of the thread slice ⇒ bit-stable across
  1T..64T, same contract as the Q8_0 FAST kernel.
- Prefetch: v1 has none (TODO: `prefetcht0 [r15_next_blk]` mirroring
  `INT8_1ROW_4BLK`'s monotonic scheme; packed blocks are only 144 B/256
  elems so the stream is short and dense).

### 2.4 Activation sums (`S_j`) — computed once per matmul call

New helper `q8_block_sums(K)` → fills `q8_xsum[b]` (int32 per 32-block,
`.bss` next to `q8_xs`, `matmul.asm:807`):

```
for each 32-byte block of q8_xq:
    ymm_x  = vmovdqa [q8_xq + off]
    vpaddb   ymm_x, ymm_bias128        ; xi+128 → unsigned 1..255
    vpsadbw  ymm_s, ymm_x, ymm_zero    ; 4× u64 per-8-byte unsigned sums
    horizontal-add 4 lanes → scalar
    S = total − 4096                   ; 32×128 bias correction
    store q8_xsum[b]
```

~7 instructions per 32 elements, **once per `tp_matmul_kquant` call**,
single-threaded on the caller before dispatch (exactly where
`tp_matmul_q8_0` already calls `quantize_x_q8_0`, `shared/threads.asm:296-312`).
For K=3072: 96 blocks × ~7 ≈ 700 instructions vs ≥512 rows × 96 sub-blocks
of matmul work — negligible (≪0.1%). The helper is separate from
`quantize_x_q8_0` on purpose: zero perturbation to the shipped Q8_0 path and
its bit-exact unit tests. `q8_block_sums` replicates the quantizer's K clamp
(`min(K, Q8_MAX_K) & −32`) so `q8_xsum` indices always match `q8_xq`/`q8_xs`.

## 3. Overflow analysis — verdict: SAFE, wide margins

Per sub-block (32 elements). `|q| ≤ 15`, `|xi| ≤ 127` (quantizer clamp),
products `|xi·q| ≤ 1905`.

| Stage | Operation | Worst-case magnitude | Limit | Margin |
|---|---|---|---|---|
| `vpmaddubsw` pair-sum (int16, saturating) | `xi₁q₁+xi₂q₂` | `2·1905 = 3,810` | `±32,767` | **8.6×** — saturation unreachable |
| `vpmaddwd` quad-sum (int32) | `Σ₄ xi·q` per lane | `4·1905 = 7,620` | `±2³¹` | huge |
| `P_j` (whole sub-block, int32) | `Σ₃₂ xi·q` | `32·1905 = 60,960` | `±2³¹` | huge |
| `S_j` (int32) | `Σ₃₂ xi` | `32·127 = 4,064` | `±2³¹` | huge (psadbw lane: `8·255=2,040` in u64) |
| `vcvtdq2ps` per-lane partial (fp32) | quad-sum ≤ 7,620 | exact for all int `< 2²⁴` | — | **exact conversion** |
| FP32 accumulator over K=3072, worst case all-signs-aligned | `8·(3072/32)·7,620`-class… bounded by `K·1905 ≈ 5.85e6` times coefficient ratio — integer parts stay `< 2²⁴` per `vcvtdq2ps` drain | same FMA rounding class as shipped Q8_0 kernel | — | deterministic per row |

Notes:

- The only saturating instruction in the chain is `vpmaddubsw`, and with
  `|q| ≤ 15` it cannot saturate even on adversarial inputs (all `q=15`,
  all `xi=−127` ⇒ pair-sum `−3,810`). Contrast the Q8_0 path, where pairs
  reach `2·127·127 = 32,258` — 98% of the int16 range. The INT8 Q4_K chain
  is *safer* than the shipped FAST_Q8 chain.
- No accumulation into int32 across sub-blocks is needed (each sub-block
  drains to FP32 via `vcvtdq2ps`+FMA, like Q8_0), so there is no
  K-dependent flush/rescale rule. Even if one did accumulate `P` in int32
  across a whole row, `K·1905` overflows int32 only at K > 1.1M — far beyond
  `Q8_MAX_K = 16384`.
- `S_j` via biased `vpsadbw`: per-64-bit-lane sums ≤ 2,040 fit u64 trivially;
  the bias correction `−4096` is exact in scalar arithmetic.

**Verdict: no overflow or saturation is reachable for any legal inputs.
No rescaling, flushing, or input restrictions required.**

## 4. FAST_Q8 interaction and correctness contract

- **This is an FAST_Q8=1-mode kernel.** Activations come from
  `quantize_x_q8_0` — the identical quantized activations the Q8_0 FAST path
  already consumes. The new kernel must exist only under `%if FAST_Q8`;
  `FAST_Q8=0` builds keep dispatching to legacy `matmul_q4k_range`.
- **Precision lost vs the FP32 path:** `x_i` is replaced by `sx_j·xi_i`,
  per-element error ≤ `0.5·sx_j = max_abs_j/254` (round-to-nearest in the
  quantizer's `vcvtps2dq`). Everything downstream (integer products, `S_j`,
  coefficients) is then *exact* given `xi` — the only approximation is the
  activation quantization itself, identical in kind and size to what Q8_0
  FAST already accepts. Precedent divergences for that same quantization:
  Qwen3-0.6B Q8_0 FAST vs PyTorch FP32: **cos 0.99965, 64/64 greedy tokens**
  (`README.md`); SmolLM2-360M FAST_Q8: **cos 0.9959 vs legacy 1.0, greedy
  still 8/8** (`docs/cpu-inference/engine-extension-plan.md:24`, WS4 gate
  report). Expect Q4_K i8-vs-legacy divergence in the same band.
- **Contract (explicit):**
  1. Given the same `xi`/`sx`, the i8 kernel is mathematically exact
     (integer-exact `P_j`/`S_j`; FP32 rounding only in coefficient scaling
     and accumulation, same class as Q8_0 FAST). Unit gate is against an
     integer oracle (section 6), *not* bit-equality with legacy.
  2. Legacy `matmul_q4k_range` (FP32 activations) remains in the tree
     permanently as (a) the exact reference, (b) the FAST_Q8=0 path, and
     (c) the correctness fallback.
  3. `dequant_row_q4k` (embedding lookup path) is untouched and stays exact.
  4. Results are **not** token-identical to legacy in general; the end-to-end
     gate is greedy agreement + logit cosine in the established FAST_Q8 band
     (section 6), not equality.
  5. Per-row results are bit-stable across thread counts (accumulation order
     per row is fixed; `xi`/`S_j` computed once pre-dispatch), preserving the
     "100% bit-for-bit identical per row for ANY partitioning" property
     claimed for `matmul_q8_0_range`.
- Dispatch: `tp_matmul_kquant` gains the same `%if FAST_Q8`
  quantize-once prologue as `tp_matmul_q8_0` (`shared/threads.asm:296-312`),
  extended with `q8_block_sums(K)` and saving the extra `r9` (kind) register.
  Kind-1 sites (worker `.run_q4k_w`, main `.kq_m4`, single-thread `.kq_s4`)
  call `matmul_q4k_i8_range` under FAST_Q8, legacy otherwise. The F32→i8
  switch is compile-time only — no runtime mode flag, no file-format change
  (v3 artifact bytes streamed are identical; section 5).
- Pre-existing hazard, not worsened: `quantize_x_q8_0` silently clamps
  `K ≤ Q8_MAX_K (16384)` (`matmul.asm:138-142`; flagged in
  `safety_assessment_plan.md:70`). Q4_K additionally requires `K % 256 == 0`
  (loader gate). The i8 kernel inherits the clamp semantics; a loader-side
  assert that `K ≤ 16384` remains a separate TODO.

## 5. Expected speedup

### 5.1 Instruction count per 32 weights (counted from source)

| | FP32 legacy (`matmul_q4k_range`) | INT8 design (this doc) | Q8_0 FAST (reference) |
|---|---|---|---|
| Vector instr / 32 w | 28: 4×`vpmovzxbw` + 4×`vpand` + 4×`vpmovzxwd` + 4×`vcvtdq2ps` + 4×`vmulps` + 4×`vsubps` + 4×`vfmadd231ps` | ~7.5: `vmovdqu` packed (½ amortized) + `vpand` (+`vpsrlw` hi) + `vmovdqa xi` + `vpmaddubsw` + `vpmaddwd` + `vcvtdq2ps` + `vfmadd231ps` | 8: 2 loads + `vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd` + `vcvtdq2ps` + `vfmadd231ps` |
| Scalar instr / 32 w | `q4k_sc_mn` call+ret ≈ 15, + 2×`vcvtsi2ss`/2×`vmulss`/2×`vbroadcastss` ≈ 6 | `q4k_sc_mn` ≈ 15 (v1; TODO inline) + coefP mul/bcast ≈ 2 + corr ≈ 3 | ~1 (scale vector load per 4 blocks) |
| Activation bytes touched / 32 w | 128 B FP32 loads | 32 B int8 (L1-resident `q8_xq`) | 32 B int8 |
| **Total ≈** | **~49** | **~27 (v1, call retained) → ~19 (inline coef)** | **~9** |
| FMA-port instr / 32 w | 12 (`vmulps`+`vsubps`+`vfmadd231ps` all compete for FP pipes) | 1 | 1 |

Raw instruction ratio legacy→i8 is ~1.8× (v1) to ~2.6× (inlined), but the
port picture improves more than the count: the legacy path spends 12
FP-pipe instructions and 8 shuffle-port widenings (`vpmovzxbw`/`vpmovzxwd`,
the latter cross-lane) per 32 weights; the i8 path spends 1 FP-pipe
instruction and moves work to the int-vector pipes (`vpmaddubsw`/`vpmaddwd`)
which are otherwise idle. Effective throughput gain should exceed the raw
count ratio.

### 5.2 Bytes streamed: identical

Both paths stream the same packed weights from DRAM: 144 B / 256 elems =
0.5625 B/weight. Q4_K therefore keeps its ~half-bytes-vs-Q8_0 advantage
(345 MB artifact vs ~620 MB Q8_0 for Qwen3-0.6B) — the current 3× deficit is
purely compute-side overhead in the FP32 unpack/FMA chain, not bandwidth.
Inferred host DRAM streaming rate from Q8_0: ~620 MB × 32.15 tok/s ≈
20 GB/s ⇒ Q4_K bandwidth ceiling ≈ 20 GB/s ÷ 345 MB ≈ 58 tok/s. The gate to
that ceiling is instruction throughput: at ~19 instr/32 weights, saturating
20 GB/s needs ~10.5 G instr/s across 4 threads (~2.6 G/thread-s) — feasible
but not free; hence the estimate below stops well short of the ceiling.

Token-time model (decode, 4T): legacy 97 ms/token vs ~17 ms pure-streaming
⇒ compute-bound. Cutting compute-side cost by ~2–2.6× (count) with better
port balance ⇒ ~35–45 ms/token ⇒ **25–29 tok/s** central estimate.

### 5.3 Estimate and confidence

- **Decode (4T, Qwen3-0.6B-Q4_K): 24–34 tok/s (2.3–3.3× vs 10.30 tok/s),
  central ≈ 28 tok/s.**
  - Confidence high (>85%): ≥ 18 tok/s — i.e. ≥1.8× legacy and comfortably
    past llama.cpp's 15.2 tok/s (their dual-matmul structure is exactly what
    the `S_j` trick eliminates; our per-sub-block vector work is strictly
    less).
  - Confidence medium (~55%): ≥ 30 tok/s.
  - Confidence low-medium (~35%): exceeds Q8_0's 32.15 tok/s (plausible —
    half the bytes, comparable per-weight instruction count — but the scalar
    coefficient work and unpack are real overhead Q8_0 doesn't pay).
- **Prefill:** same matmul-bound share improves similarly (17.0 → ~40 tok/s
  class); quantize+sums overhead is per-token O(K) and amortizes over the
  `M ≥ 512` fused calls (QKV, gate+up) and vocab-wide lm_head.
- **Q8_0 unaffected** (separate kernels/buffers; only addition is `q8_xsum`
  BSS + optional helper). **Q6_K/Q5_K/Q2_K/Q3_K unaffected** in v1 (still
  FP32 path) — see follow-ups, section 7.

## 6. Test plan

No tests were run for this design task (WRITE FILES ONLY). The following is
the gate sequence for the implementing workstream, reusing existing harness
styles. All benchmarks serial, one at a time, idle-gated (loadavg < 0.2),
per the house protocol in `native-q4k-report.md` and `scripts/bench_suite.py`.

### 6.1 Kernel unit (extend `scripts/test_k123.py` style)

New harness `scripts/test_q4k_i8.py` + `01-qwen3-inference/test_q4k_i8.asm`
(same stdin/stdout binary protocol as `01-qwen3-inference/test_q4k.asm` /
`scripts/test_q4k.py`; K=1024, 8 rows):

1. Harness calls, in order: `quantize_x_q8_0(x,1024)`, `q8_block_sums(1024)`,
   `matmul_q4k_i8_range(packed4_8rows, x, out, 1024, 0, 8)`, plus legacy
   `matmul_q4k_range` on the same inputs for comparison.
2. **Integer oracle (primary gate, exact):** Python replicates the quantizer
   in float64 (max_abs/127 scale, round-half-even via `vcvtps2dq` semantics,
   clamp [−127,127]) to get `xi`, `sx`; computes `P_j = Σ xi·q`,
   `S_j = Σ xi` per sub-block from the packed bytes; forms
   `ref = Σ_j sx_j·(d·sc_j·P_j − dmin·mn_j·S_j)` in float64 (and float32).
   Gates: max abs err vs float32-oracle `< 1e-4` absolute (expect ~1e-6,
   FP32 accumulation class, cf. legacy `matmul_q4k_range` errs
   1.4e-07/2.9e-07 in `native-q4k-report.md`); cosine `> 0.999999` vs
   float64 oracle. Also dump `q8_xsum` via a debug export and assert exact
   int32 equality with oracle `S_j` (isolates psadbw bugs from madd bugs).
3. **Legacy comparison (secondary, band gate):** cosine ≥ 0.9990 and
   relative err in the FAST_Q8 band vs legacy FP32 result on the same
   inputs — not equality (quantization is the point).
4. **Adversarial overflow fixtures:** (a) all-max: `x` = ±127-scale spikes,
   all `q=15` rows, `sc=mn=63` → assert no saturation artefacts vs oracle
   (this is the section-3 worst case); (b) zero vector (`max_abs=0` →
   `xi=0`, `sx=0`, `S_j=0`, output exactly 0.0); (c) single-hot activation;
   (d) real GGUF Q4_K row (blk.0.attn_q row 0, as in `test_q4k.py`) with
   real activations from `native-q4k-report.md` settings.
5. **Thread-invariance:** run the unit binary's matmul over ranges
   `[0,8)`, `[0,3)+[3,8)`, per-row slices; assert bit-identical outputs
   (mirrors the Q8_0 FAST contract).
6. Regression: `scripts/test_q4k.py` (legacy path unchanged ⇒ same errs as
   `native-q4k-report.md`), `scripts/test_math.py` (Q8_0 FAST unchanged),
   `scripts/test_k123.py` (Q5/Q2/Q3 unchanged) — all must pass with the same
   numbers as baseline.

### 6.2 Greedy-token equality vs legacy path

Per the WS1 gate (`native-q4k-report.md`, `scripts/verify_q4k.py` step 4):
same prompt, `-n 48 -t 4`, both EOS-terminated. Gate for i8:
- first ≥ 16 generated tokens identical to legacy-FP32 build (WS1 observed
  Q4_K v3 and Q8_0 sharing opening tokens; a few-token divergence later is
  acceptable **only** if logit cosine stays in band);
- logit cosine (vs legacy, `--raw` dumps where available) ≥ 0.9959-class —
  i.e. no worse than the accepted SmolLM2 FAST_Q8 divergence; Qwen3 Q8_0
  FAST precedent is 0.99965.
- If greedy diverges early: bisect per-layer (attn vs FFN vs lm_head) —
  lm_head/embed-adjacent matrices have the widest logit leverage; check
  `S_j` sign/bias first (most likely bug site), then hi-nibble lane order.

### 6.3 Bench protocol (`scripts/bench_suite.py`)

Serial, lock-arbitrated, quiet-host gated (existing suite behaviour):
```
python3 scripts/bench_suite.py --engine llmasm --models qwen3-0.6b-q4k \
    --threads 1,2,4,8 --reps 3 --gen 64
python3 scripts/bench_suite.py --engine llmacpp --models gguf-qwen3-0.6b-q4_k_m \
    --threads 4 --reps 3
python3 scripts/bench_suite.py --engine llmasm --models qwen3-0.6b-q8_0 \
    --threads 4 --reps 3   # control, must be unchanged ±noise
```
Report medians + all samples (suite already does 1 warmup + N reps, median),
record loadavg/confidence from suite JSON. Success criteria: Q4_K decode
≥ 20 tok/s at 4T (design §5.3), Q8_0 control within ±3% of 32.15 baseline,
prefill improved similarly.

## 7. Risks, open questions, follow-ups

1. **Sketch defects (fix at implementation):** patch sketch H2/H3 contain
   deliberately marked TODOs — indexed RIP-relative addressing
   (`[rel q8_xsum + r11*4]` is not encodable), a register collision in
   `q8_block_sums` pseudocode, and un-audited `q4k_sc_mn` clobber ranges.
   None affect the design; all are mechanical.
2. **Single-accumulator latency (v1):** the sketch uses one FP32 accumulator;
   the `maddubs→maddwd→cvtdq→fma` chain latency may cap v1 below the §5
   estimate. Mitigation is the documented TODO (rotate 4 accs by `j&3`).
   If v1 still ≥ 20 tok/s, accept and optimize later.
3. **Hi-nibble word-shift proof** (§2.1) relies on little-endian word
   layout; unit gate 6.1(2) covers it exactly (integer oracle).
4. **Non-Q4_K formats:** Q6_K (`w = d·sc·(q−32)`, q∈[0,63] assembled from
   ql/qh bit fields) fits the same trick structurally
   (`Σ xi·(q−32) = Σ xi·q − 32·S_j` — needs unpacked 6-bit q in byte lanes,
   more shuffle work than Q4_K's nibble mask). Q5_K is affine like Q4_K
   (`d·sc·q − dmin·mn` with 5-bit q incl. qh bitmask — same math, more bit
   assembly). Q2_K/Q3_K affine forms also admit it. Out of scope here;
   Q4_K first (dominant tensor count in Q4_K_M: 168/196 matrices).
5. **`Q8_MAX_K` clamp** (§4): loader-side `K ≤ 16384` assert is a separate,
   pre-existing TODO (`safety_assessment_plan.md:70`); i8 inherits it.
6. **Assumption stated:** host is AVX2/FMA/F16C (per `native-q4k-report.md`
   host line); `vpmaddubsw`/`vpmaddwd`/`vpsadbw`/`vcvtph2ps` are already used
   by shipped kernels on this host, so no new ISA requirements.

## References

- `shared/matmul.asm` — `quantize_x_q8_0` (:137), `INT8_1ROW_4BLK` (:227),
  `matmul_q8_0_range` FAST (:282), v3 rationale (:813-822), `q4k_sc_mn`
  (:845), `dequant_row_q4k` (:889), `matmul_q4k_range` (:1000).
- `shared/threads.asm` — `tp_matmul_q8_0` quantize-once (:296),
  `tp_matmul_kquant` (:487), kind dispatch (:225-251, :540-607).
- `docs/cpu-inference/data/native-q4k-report.md` — WS1 gates and baselines.
- `docs/cpu-inference/data/q4k-int8-patch-sketch.diff` — WS28 sketch (this task).
...[truncated 8184 chars]