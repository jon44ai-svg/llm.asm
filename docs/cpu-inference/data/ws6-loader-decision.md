# WS6 — Direct-GGUF vs packed-.asmbin-v3 loader decision (PROVISIONAL)

**Status: PROVISIONAL — pending the WS1 (Q4_K kernel) freeze.** This note
scores a direct-GGUF loader against the packed `.asmbin` v3 path on
*loader mechanics only*. It was written from a layout probe of the two
real Qwen3-0.6B GGUFs (below), not from tok/s benchmarks.

> **No tok/s or end-to-end latency claims are made.** The host was
> contended during this probe (10 worktrees active; load average moved
> 0.08 → 0.30 across the session), so decode-speed numbers would be
> meaningless. The only timing here is *header-parse latency* (Python
> reference parser vs. a 128-byte header read), which bounds the
> loader-work difference without pretending to be a benchmark.

## Evidence base

| Artifact | What it proves |
|---|---|
| `scripts/gguf_layout_probe.py` (WS6, this workstream) | Resolves the `.layer_lp` 11-pointer recipe to GGUF names/offsets/types for L0 + L27, stride-checks all 28 layers in both files. Output: `docs/cpu-inference/data/ws6-gguf-layout-probe.txt` (+ `.json`). |
| `scripts/gguf_import.py` `GGUF` / `._tensor_bytes` | Reference parser reused by the probe (imported, not copied). Header parse, `data_start`, per-tensor `(dims, typ, off)`. |
| `scripts/export_gguf.py` (v3 emission) | Copied-verbatim packed bytes, `LAYER_MATS` order, kind table at `HDR_OFF_LM_HEAD` (offset 112), homogeneity refusal. |
| `shared/transformer.asm` `.layer_lp` (line 817) + v3 kind resolution (`.stride_v3` :412, `.dim_stride_v3` :851, `.q_stride_v3` :893, homo gate `.v3_hom_lp` :309) | The 11-pointer arithmetic a direct loader must replace or bypass. |
| `shared/constants.inc` header (offsets 0–127) | 128 B header; v3 kind table reuses the LM-head slot at 112..119. |
| Main-tree `models/qwen3-0.6b-q4k.asmbin` (read-only), 345,477,376 B | v3 artifact: version 3, flags `0xB` (TIED\|QK_NORM\|KQUANT), `layer_stride=8,856,576`, kind words all `0x2AAA` (28× all-Q4_K) — i.e. a *homogeneous repack*, not the Q4_K_M file as-is. |
| Main-tree `models/gguf/Qwen3-0.6B-Q4_K_M.gguf` (396,705,472 B) + `…-Q8_0.gguf` (639,447,744 B) | Probe inputs (read-only). Both: GGUF v3, 310 tensors, 32 kv, `data_start=5,952,192`. |

## Probe findings (both files, 0 hard errors)

Hard errors = missing tensor, wrong dims, overlap, out-of-bounds,
non-F32 norm. **Both files pass all hard checks** — every one of the
28×11 recipe tensors exists,, has the expected ggml dims, F32 norms,
and tiles its layer span gap-free, in-bounds, non-overlapping. The
soft flags below are exactly the loader-work differences.

### F1 — Q4_K_M is mixed-tag; spans are non-uniform
`Q4_K_M` matrices: `q,k,o,gate,up = Q4_K` everywhere; `v,down = Q6_K`
on layers {0,1,2,5,8,11,14,17,20,23,24,25,26,27} (14/28) and `Q4_K`
on the other 14. Embed `token_embd = Q6_K`. Actual layer spans are
therefore bimodal: **9,937,920 B (Q6 layers) vs 8,856,576 B (all-Q4_K)**.
The all-Q4 span equals the homogeneous-recipe span (L0-q `blk=144`),
and equals the shipped `.asmbin` `layer_stride`. Kind words: `0x3ABA`
(mixed) vs `0x2AAA` (all-Q4_K). Consequence: no single `layer_stride`
addresses the Q4_K_M GGUF — addressing needs per-layer bases (table
or name lookup), and per-tensor kind dispatch, not one `blk_bytes`.

### F2 — Writer order ≠ recipe order (both files)
GGUF writer emits `attn_k, attn_k_norm, attn_norm, attn_output,
attn_q, attn_q_norm, attn_v, ffn_down, ffn_gate, ffn_norm, ffn_up`
(alphabetical-ish). `.layer_lp` walks `in_norm, q_norm, k_norm,
post_norm, q, k, v, o, gate, up, down`. Probe: **QKV-contiguous
0/28 layers, gate+up-contiguous 0/28 layers, recipe intra-layer
offsets differ on 28/28 layers (Q4_K_M)** — in *both* files. The
engine's fused calls (`tp_matmul_kquant` over Q+K+V `:952` and over
gate+up `:1242`, relying on `q` immediately followed by `k,v` with
zero padding) cannot run on GGUF bytes as stored. A direct loader
must either split those calls per tensor (7 calls/layer, one kind
each) or build a gather/repack path — which is export with extra steps.

### F3 — Q8_0 GGUF is uniform but has no v3 tag
All 197 matrices `Q8_0` (incl. embed), one span **16,720,896 B**
(= the v2 `.asmbin` stride — same number, coincidence of row math),
row bytes 1088/2176/3264 — identical to the v2 split-row strides.
But the v3 engine accepts only tags {2,3} (Q4_K/Q6_K packed); Q8_0
would dispatch to the existing `tp_matmul_q8_0` path. Note the GGUF
Q8_0 block layout (34 B/block interleaved `scale+qs`) is **not** the
`.asmbin` v1/v2 split layout (`[qs][scales]` per row), so even Q8_0
direct needs a second stride/kernel variant — `matmul_q8_0_range`
assumes split rows (`row + K` = scales). Direct-GGUF Q8_0 ≠ free.

### F4 — Alignment is fine; it is not a blocker
Every matrix tensor starts 32 B-aligned (ggml `general.alignment`
absent ⇒ default 32; `data_start=5,952,192`). In the recipe-model
walk no pad64 is ever insertable for Qwen3-0.6B (all row bytes are
64-multiples at these Ks), which is why the probe found 0 pads.
Direct-GGUF pointers inherit ≥32 B alignment; the engine's ALIGN64
between tensors is a no-op for these shapes. (AVX2 unaligned loads
tolerate 32 B anyway.)

### F5 — Tokenizer: GGUF carries vocabulary, not the engine's blob
Both GGUFs carry `tokenizer.ggml.tokens` (151,936 strings, ~1.37 MB
raw), `.merges` (151,387), `.token_type`, `.eos_token_id=151645` —
everything needed to *build* the `.asmbin` tokenizer blob (byte→tok
map, offsets/bytes, Fibonacci merge HT, 524,288×16 B = 8 MiB).
Neither file carries that blob; `build_tokenizer_blob()`
(`export_weights.py:121`) consumes HF `tokenizer.json`. So a direct
loader still needs a tokenizer-blob builder fed from GGUF kv (byte-
level BPE pre-tokenization differs: GGUF `gpt2`/`qwen2` kv vs
tokenizer.json merges — must be verified token-for-token), **or** a
sidecar blob file. The 5.95 MB GGUF header is mostly this tokenizer
kv; the `.asmbin` tokenizer section is 9,973,952−128 ≈ 9.97 MB
(dominated by the 8 MiB HT).

## Scored comparison

Scores: 5 = best for that criterion. "Packed-v3" = today's `.asmbin`
v3 (homogeneous repack); "Direct-GGUF" = runtime reads GGUF tensors
in place. Evidence tags reference findings above.

| Criterion (weight) | Packed-v3 | Direct-GGUF | Why |
|---|---|---|---|
| **Header-parse latency** (low) | **5** — 128 B header; read ~0.03 ms warm (measured). All lengths precomputed; loader does bounds checks only. | **2** — median **231 ms (Q4_K_M) / 195 ms (Q8_0)** for Python `GGUF()` incl. full kv incl. tokenizer lists (`data_start=5,952,192` B walked). An asm parser skipping tokenizer kv values still walks ~300 tensor infos + strings; expect low-ms, not 0.03 ms. | One-time startup cost; ~3–4 orders apart in reference impl. Not a tok/s claim. |
| **mmap RAM / footprint** (med) | **5** — file is 345 MB (v3 repack) with tokenizer blob (~10 MB) before weights; mmap is demand-paged, RSS grows only as layers are touched. | **4** — file is 397 MB (Q4_K_M mixes Q6_K: *larger* than the all-Q4 repack); same demand paging; but a pointer table (~310 entries) + during-load kv transient if tokenizer lists are materialized. | Comparable; v3 wins slightly because repack drops the heavy Q6_K `v/down` to Q4_K. Neither copies weights to RAM. |
| **Tokenizer-blob need** (high) | **5** — blob prebuilt at export (`build_tokenizer_blob`); loader validates spans only (`transformer.asm` tokenizer section checks). | **2** — must build blob (or HT) at load from `tokenizer.ggml.*` kv, incl. GPT-2 byte→unicode mapping and merge-rank HT construction. ~10 MB transient + build time at every startup, or a sidecar file (then it is no longer "direct"). F5. | Biggest hidden cost of direct; the blob build is the exporter's work moved to startup. |
| **Tag / kind complexity** (high) | **3** — kind table exists (1 B embed + 2×28 B words) but engine *rejects* non-homogeneous files (`.v3_hom_lp`); exporter refuses Q4_K_M without `--allow-mixed`. Current v3 artifact is homogeneous by repack. | **3** — no table needed (type is in the tensor info), but dispatch becomes per-tensor (7 kinds/layer) and the fused-QKV assumption breaks (F2). Mixed Q4_K/Q6_K then *just works* — the one place direct is simpler long-term. | Tie today; direct wins only if WS1 freezes a per-tensor-kind ABI (see below). |
| **One loader, all K-quants** (high) | **2** — v3 covers Q4_K/Q6_K *packed homogeneous* only. Q8_0 needs v1/v2; Q2_K/Q3_K/Q5_K/IQ need new versions/kernels (+ exporter changes each time). | **5** — one parser + name→pointer resolution covers every GGUF quant the kernels support; new quant = new kernel, no format bump, no repack. This is direct's headline advantage. | Decisive for a multi-quant roadmap; irrelevant if only homogeneous Q4_K ships. |
| **Failure modes** (med) | **4** — fixed header + spans bounds-checked up front (`span_in_file`); exporter asserts stride uniformity. Corruption fails fast at load. | **3** — more up-front surfaces: string names, variable kv types (GGUF v2/v3, alignment variants), unknown tensor types (probe: none here, but `._tensor_bytes` fallback `len(dims)*8` silently mis-bounds unknown types — a direct loader must hard-fail instead), writer-order variance across GGUF producers (F2 is per-file, not a spec guarantee). | Packed fails closed; direct must implement the fail-closed checks itself. |
| **Fused-matmul compatibility** (med) | **5** — exporter writes recipe order; `q‖k‖v` and `gate‖up` contiguous; 2 fused calls/layer. | **1** — 0/28 layers contiguous in either file (F2); needs 7 unfused calls/layer or a repacking gather. Unfused-call overhead is unmeasured (no benchmarks this pass — host contended). | Structural, not tunable; the single strongest argument for packed *today*. |

**Weighted read (equal weights): packed-v3 = 29/35, direct-GGUF = 20/35.**
The gap is tokenizer-blob-at-load (F5) + fused-call breaks (F2) +
homogeneous-stride assumptions baked into `.layer_lp`. Direct-GGUF
wins only on the "all K-quants, one loader" axis — which matters
exactly to the extent WS2/WS3 (Q2/Q3/Q5_K, IQ) land kernels.

## Recommendation (PROVISIONAL, pending WS1 freeze)

**Keep packed-v3 as the shipping path; do not build a direct-GGUF
loader until WS1 freezes the Q4_K kernel ABI.** Rationale: every
direct-path cost above (per-tensor dispatch, split fused calls,
tokenizer build at load) is a *kernel/loader-interface* decision
that WS1's freeze either makes cheap or makes moot. Building direct
now means guessing that interface; building it after the freeze is
a contained loader change (checklist below).

Revisit trigger: if WS1 freezes `tp_matmul_kquant`-style per-tensor
dispatch (kind per call, no contiguity assumption) **and** a second
K-quant kernel (WS2/WS3) lands, direct-GGUF's score on
tag-complexity rises to 4–5 and it becomes the better long-term
default — at which point packed-v3 becomes the *export* of record
for the tokenizer blob only.

### Exact loader changes a direct-GGUF path would need (post-freeze)

1. **Parser (asm or C harness):** read magic/version/counts; walk kv
   *skipping* values by type (must handle all 13 GGUF kv types +
   arrays); read 310 tensor infos `(name, dims, type, off)`; compute
   `data_start` from `general.alignment` (default 32). Hard-fail on
   unknown kv/tensor types — do not mimic `._tensor_bytes` fallback.
2. **Name resolution:** replace `.layer_lp` stride arithmetic
   (`imul CTX_LAYER_STRIDE`, ALIGN64 chain) with a 28×11 pointer +
   kind table built from tensor infos (`blk.{l}.<suffix>.weight`).
   Keep the 11-slot order as the table layout so `.layer_lp` body
   is untouched except for pointer loads.
3. **Per-tensor dispatch:** replace the one-`blk_bytes` strides
   (`.stride_v3`, `.dim_stride_v3`, `.q_stride_v3`) with per-tensor
   `row_bytes = K/256 * blk(type)`; replace fused QKV/gate+up calls
   with per-tensor `tp_matmul_kquant` calls (kind from tensor type:
   Q4_K→1, Q6_K→2). Q8_0 tensors dispatch to `tp_matmul_q8_0` with a
   GGUF-block-layout variant (interleaved 34 B blocks — new kernel
   or dequant-to-split at load; F3).
4. **Tokenizer:** build the `.asmbin` blob in RAM from
   `tokenizer.ggml.tokens/merges` at load (byte→tok + offsets +
   merge HT, `HT_MASK=524287`), verify against `tokenizer.json`
   build token-for-token; or ship blob as sidecar (then document
   the loader as "GGUF weights + sidecar tokenizer").
5. **Validation:** reuse `span_in_file` discipline per tensor
   (abs_off + bytes ≤ file size, no overlap); verify dims vs kv
   (`embedding_length` etc.) as the probe does; verify tied embed
   (no `output.weight`) or add lm_head pointer.

## Failure-mode checklist for either path (from probe flags)

- Mixed-tag Q4_K_M into homogeneous v3 → engine rejects at load
  (`.v3_hom_lp`); exporter already refuses without `--allow-mixed`.
- GGUF with unknown tensor type → probe `UNVERIFIABLE` flag; direct
  loader must reject, packed exporter already raises.
- Untied `output.weight` present → both paths need lm_head handling;
  probe reports it (absent in both Qwen3-0.6B files → tied).
- Non-F32 norm (e.g. F16 norms in some GGUFs) → hard error in probe;
  engine `rmsnorm_*` reads raw fp32 — needs conversion or reject.

## Reproduction

```sh
python3 scripts/gguf_layout_probe.py \
  --gguf /home/jon/code/withcursor/llm.asm/models/gguf/Qwen3-0.6B-Q4_K_M.gguf \
  --gguf /home/jon/code/withcursor/llm.asm/models/gguf/Qwen3-0.6B-Q8_0.gguf \
  --json docs/cpu-inference/data/ws6-gguf-layout-probe.json
# exit 0 = no hard errors; flags printed per file. Raw output saved as
# ws6-gguf-layout-probe.txt alongside this note.
```

Header-parse times quoted above are medians of 3 `GGUF()` constructions
per file on a contended host (load 0.08–0.30); treat as order-of-
magnitude, not a benchmark. No inference was run for this decision.
