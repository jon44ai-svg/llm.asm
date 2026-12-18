# WS26 — Mixed Q4_K/Q6_K support for .asmbin v3 (design)

**Status: design only (Wave 4 prep). No engine code changed.** Companion:
`ws26-patch-sketch.diff` (unified-diff sketch, not applied).
Scope: make the v3 packed loader accept MIXED Q4_K/Q6_K files natively —
verbatim packing, no requantization — while keeping homogeneous behavior
bit-identical. This is the packed-v3 analogue of WS6 finding F1
(`ws6-loader-decision.md`): it is **not** a direct-GGUF loader; the exporter
still repacks to recipe order, it just stops requantizing Q6_K to Q4_K.

## 1. Decision summary

| Question | Decision |
|---|---|
| Version bump? | **No.** `.asmbin` version stays 3. One new flag bit distinguishes mixed files: `HDR_FLAG_MIXED = 32` (bit 5; bits 1/2/4/8/16 taken). This follows the WS2/WS5 additive-in-v3 precedent exactly. |
| Kind-table width / per-layer word format? | **Unchanged.** Table stays `byte0 = embed tag` + `L × uint16 LE`, bits `[2i..2i+1]` = tag of matrix `i ∈ (q,k,v,o,gate,up,down)`. Two bits already encode the only mix in scope ({2=Q4_K, 3=Q6_K}); probe words `0x2AAA`/`0x3ABA` are existing-format values. No widening, no side table. |
| Layer addressing with non-uniform spans? | **Uniform padded stride.** Exporter zero-pads every layer slot to `HDR_LAYER_STRIDE` = max layer span. Loader base walk `off_layers + l × stride` is unchanged everywhere (loader, `.layer_lp`, verify_ref). Cost on 0.6B Q4_K_M: +15,138,816 B (+5.4% of layers region, demand-paged zeros). |
| Per-tensor dispatch mechanism? | **Kind-word decode** at forward time (chosen) — each tensor's tag read from its layer word, `blk_bytes_of_tag(tag−1 → kind 1/2)`, same idiom the o/down sites already use. Pointer/offset table rejected (§6). |
| Fused calls in mixed mode? | **Split per-tensor**: QKV fused → 3 calls, gate+up fused → 2 calls (7 `tp_matmul_kquant` calls/layer). o, down, lm-head, embed already dispatch per-tensor today — untouched. Homogeneous files keep the fused calls bit-for-bit. |
| New CTX state? | One u32 `CTX_MIXED` **appended at 440** (after WS5 specials 416–436); `CTX_SIZE 440 → 448`. Nothing inserted in 216–375. |

## 2. Evidence base (all read in main tree, read-only)

| Artifact | What it proves |
|---|---|
| `shared/constants.inc:45-93` | v3 kind table at `HDR_OFF_LM_HEAD=112` (u64 offset; 120–127 zero); tags 2=Q4_K/144B, 3=Q6_K/210B; WS2 tags 4/5/6 ride byte0 with zero layer words (field 0 = "use embed tag"). Flags in use: 1,2,4,8,16. |
| `shared/constants.inc:202-217` | `CTX_WEIGHT_KIND@392`, `CTX_EMB_TAG@396`, `CTX_LAY_KINDS@400`, `CTX_QK_NORM@408`, WS5 specials 416–436, `CTX_SIZE=440`. Sole consumer of `CTX_SIZE` is `g_ctx: resb CTX_SIZE` (`transformer.asm:1613`); all TUs share the one define. Note the unused 412–415 pad after the u32 `CTX_QK_NORM` — deliberately **not** used (see R1). |
| `shared/transformer.asm:346-431` (`.v3_hom_lp` :401) | Homogeneity gate: every layer word must equal word 0, every field ∈ {2,3}; WS2 branch (:386-400) requires all words 0. Runs **before** tokenizer/stride/weight resolution — rejection is fail-closed with no tensor bytes touched. |
| `shared/transformer.asm:506-528` (`.stride_v3`), `:530-603` | One `blk_bytes` (layer-0 q tag) grades r9/r12/r8; reused for embed span (:530), minpay check vs `CTX_LAYER_STRIDE` (:588), layers extent `stride×L` (:591-603) via `span_in_file`. |
| `shared/transformer.asm:932-1047` (`.layer_lp`) | 11-pointer recipe: base `imul [CTX_LAYER_STRIDE]` (:938), norms chain (:941-961), then ALIGN64-separated q/k/v/o/gate/up/down into `[rsp+56..104]` graded by single r12 (dim-stride from layer-0 q tag, :973-988) and r13 (q-stride, :1017-1031). |
| `shared/transformer.asm:1057-1085, 1329-1346, 1361-1385, 1399-1416, 1443-1451, 866-917` | Dispatch sites. QKV fused uses **q tag (field 0)** for all of q+k+v (:1071-1081); gate+up fused uses **gate tag (field 4, shr 8)** (:1370-1381); o uses **field 3 (shr 6)** (:1331-1342); down uses **field 6 (shr 12)** (:1401-1412); lm-head/embed use `CTX_EMB_TAG` (:897-905, :1445). Decode idiom: `rax=CTX_LAY_KINDS; r9=[rsp+16]<<1; movzx r9d,word[rax+r9+1]; shr/and 3; (field0→emb fallback); add r9,-1` → kind 1=Q4_K, 2=Q6_K. |
| `shared/threads.asm:481-487` + `shared/matmul.asm:1000,1273,886,1194` | `tp_matmul_kquant(W,x,out,M,K,kind)` → `matmul_q4k_range`/`matmul_q6k_range` already exist with per-call kind; **no threads/matmul changes needed**. Hazard: unknown kind defaults to Q6_K (`threads.asm:550`) — the loader gate is the only guard (R5). `blk_bytes_of_tag` (`transformer.asm:1619-1647`): eax=tag → ecx∈{144,210,176,84,110}, preserves rax, clobbers rcx/flags only. |
| `scripts/export_gguf.py:295-312,341-362,373` | `--verbatim` refuses non-homogeneous without `--allow-mixed`; `--requantize-q4k` emits homogeneous all-Q4 (`0x2AAA`). Verbatim path + kind-word computation (:285-287) already produce true mixed words; layer loop asserts uniform stride (:359) — the three things to change. |
| `scripts/verify_ref.py:124-125` | **Oracle gap**: `_load_weights` early-returns for v3 — `forward_token` cannot run on any v3 file today. Building the v3 oracle is part of this change (§8). Header unpack (:35) stops at offset 112; kind-table offset not yet read. |
| `docs/cpu-inference/data/ws6-gguf-layout-probe.json` (0.6B Q4_K_M) | Mixed layers {0,1,2,5,8,11,14,17,20,23,24,25,26,27} word `0x3ABA` (15034), pure layers `0x2AAA` (10922); spans bimodal 9,937,920 vs 8,856,576; embed Q6_K 127,626,240 B; counts 168 Q4_K + 29 Q6_K matrix tensors (incl. embed). Q8_0 probe entry is out of scope (no v3 tag). |
| `docs/cpu-inference/data/native-q4k-report.md:34-35` | WS1 freeze: "Any change to tag bits, offsets 112–127, homogeneity, or stride math re-opens WS1" — this workstream is that deliberate, scoped re-opening of **homogeneity only**, under an opt-in flag. |

Line numbers are main-tree at design time; the sketch is written to apply
with normal fuzz.

## 3. Format spec (delta from frozen v3)

- **Version**: 3 (unchanged). **Flags**: bit 32 `HDR_FLAG_MIXED` set iff mixed.
  All other header bytes, the WS5 specials extension (128–255), and EOS slots
  unchanged. `HDR_OFF_LM_HEAD` (112–119) still holds the kind-table offset;
  120–127 still zero.
- **Kind table**: layout unchanged (1 + 2L bytes, tail, 64B-aligned). Mixed
  files write the *true* per-layer words (e.g. `0x3ABA`); homogeneous files
  write exactly today's words. Embed byte = true embed tag (3 for Q4_K_M).
- **`HDR_LAYER_STRIDE`**: still the uniform layer pitch. Homogeneous: the
  common span (today's value). Mixed: **max** span; each layer slot is
  zero-padded at its tail to this pitch. This is the only layout delta, and
  only mixed files have nonzero padding.
- **Layers region**: recipe order per layer, unchanged (attn_norm, [q_norm,
  k_norm], ffn_norm F32 verbatim, then q,k,v,o,gate,up,down with pad64 before
  each matrix — exporter's existing writer). Padding bytes are zero and are
  never read by the loader (minpay/extent checks only bound them).

Why a flag bit and not version 4: (a) house precedent — WS2 (tags 4–6) and
WS5 (specials extension) both extended v3 additively behind flags; (b) old
loaders fail **closed and early**: version 3 + unknown bit 32 is ignored by
the version/flag tests, then `.v3_hom_lp` rejects mixed words before any
weight byte is touched (§7); (c) every version consumer (`verify_ref` assert
`:37`, exporter `VERSION_V3`) stays untouched. If the coordinator prefers a
v4 bump for semantic cleanliness, the delta is small and noted in §10/Q1 —
but it buys nothing functionally, since a flag-clear v4-homogeneous file
would either need a second format flavor or be treated as v3 anyway.

## 4. Loader changes (`shared/constants.inc`, `shared/transformer.asm`)

Register/stack conventions used below: `model_init` — rbx=&g_ctx, r15=mmap
base, r14=validated file_size; `transformer_forward` — `[rsp+0]`=pos,
`[rsp+16]`=layer l, `[rsp+24..104]`=11 tensor ptrs (24 in_norm, 32 q_norm,
40 k_norm, 48 post_norm, 56 q, 64 k, 72 v, 80 o, 88 gate, 96 up, 104 down).

### 4.1 `constants.inc`
- `HDR_FLAG_MIXED = 32` after the specials define block.
- Kind-table comment gains the mixed paragraph (flag set ⇒ words authoritative
  per-tensor, fields ∈{2,3}; stride = uniform max span).
- Append `%define CTX_MIXED 440` (u32) after `CTX_NL2@436`; `CTX_SIZE 440→448`.
  **216–375 arena region, 392–436 existing fields: untouched.** (The 412–415
  pad hole after `CTX_QK_NORM` is left alone: append-only placement is the
  WS4→WS5 precedent, keeps the specials block contiguous, and costs 8 B of
  bss. Filling the hole is a viable zero-growth alternative if the coordinator
  insists on `CTX_SIZE==440` — flagged in §10, not recommended.)

### 4.2 Flag store (`model_init`, right after the `CTX_QK_NORM` store, ~:166)
`CTX_MIXED = (CTX_WEIGHT_KIND==1 && (flags & HDR_FLAG_MIXED)!=0)` — v1/v2 and
homogeneous v3 always store 0. (`CTX_WEIGHT_KIND` is already final at
`.ver_done`.)

### 4.3 Kind gate (~:373-431) — mixed branch added, frozen branches untouched
Embed-tag range check [2,6] unchanged. Then, **before** the WS2/homogeneous
branch at :386:
- If `CTX_MIXED==0`: fall through to today's code verbatim (WS2 zero-word
  loop :391-400, hom loop :401-430).
- If set: require `CTX_EMB_TAG ∈ {2,3}` (WS2 tags 4–6 cannot mix — their
  layer words are zero sentinels), then new `.v3_mixed_lp`: for each layer
  word, each of 7 fields ∈ {2,3} else `.err_bad_hdr`. No cross-layer equality.
  Register discipline mirrors `.v3_tag_lp`: rcx reloaded from `CTX_LAY_KINDS`
  per iteration, r9d=word, r10d=field idx, r11d=field, r8=layer ctr; rbx/r14/r15
  preserved. All-equal words also pass (mixed is a superset) — harmless.
- Field 0/1 (Q8_0 sentinel/legacy) in a mixed file ⇒ reject. This matters:
  downstream `tp_matmul_kquant` silently defaults unknown kinds to Q6_K.

### 4.4 Init strides (`.stride_v3` :506-528; embed span :530-543; minpay :545-603)
- Mixed: r9/r12/r8 graded at **tag-2 blk (144)** regardless of layer-0 q tag.
  Proof of validity: `span(word) ≥ span(all-2)` because per-tensor byte size
  is monotone in blk (210>144) and `align64` is monotone, norms identical —
  so the minpay lower bound computed at 144-grain is ≤ every real layer span
  ≤ padded `CTX_LAYER_STRIDE`; the :588 check keeps its meaning with no false
  rejects, and the layers-extent `span_in_file(stride×L)` (:591-603) is
  unchanged thanks to uniform padding.
- Embed span in mixed mode must **not** reuse r9 (144-grain): compute
  `vocab × (dim/256 × blk_bytes(CTX_EMB_TAG))` with the same `mul`/`test rdx`
  overflow discipline as :530-534, then fall into the existing span check.
  (Homogeneous path keeps today's r9 reuse untouched — note today's reuse is
  exact only when embed tag equals layer tag; that latent laxity for
  embed≠layer homogeneous files is pre-existing and deliberately not fixed
  here, per the bit-identical mandate; the mixed path is exact. See R9.)
- Tokenizer, final-norm, specials handling: unchanged.

### 4.5 Forward pointer chain (`.layer_lp` :932-1047)
Base `imul rax,[CTX_LAYER_STRIDE]` (:938) **unchanged** (uniform padding).
Norms segment (:941-961) shared/unchanged. Mixed mode branches (before the
:965 `cmp CTX_WEIGHT_KIND` single-blk blocks) to a new `.mixed_ptrs` chain
that fills the **same** `[rsp+56..104]` slots and rejoins before 3a:
- Load `word_l → r10d` once (`CTX_LAY_KINDS + 2l + 1` via `r9` — `rax` holds the live cursor).
- Per tensor i (cursor rax live across calls): `r11d = (word>>(2i))&3`
  (≠0 guaranteed by §4.3 — no WS2 fallback on this path); `blk` via
  `blk_bytes_of_tag` (rax preserved by callee; sketch still mirrors the
  house push/pop idiom); `r13 = (K>>8)*blk`; `ALIGN64 rax`; store slot;
  `rax += rows*r13`. (K,rows): q(dim,q_dim) k(dim,kv_dim) v(dim,kv_dim)
  o(q_dim,dim) gate(dim,hidden) up(dim,hidden); down: ALIGN64+store only
  (size never needed, as today). `ALIGN64` before **every** store exactly as
  homogeneous (:991/997/1003/1007/1036/1042/1046) — required so future
  non-64-multiple shapes stay correct; also makes split QKV/gate-up immune
  to inter-tensor pad gaps (pre-existing fused-contiguity fragility, §5).
- Homogeneous/Q8_0 flow: identical pointer math; the only inserted
  instruction on that path is a fallthrough-equivalent `jmp .ptrs_done`
  after the existing down-store (so `.mixed_ptrs` can sit out-of-line).
  `.mixed_ptrs` is placed after `transformer_forward`'s `.done` ret, before
  the next global label — NASM local-label scoping is preserved.

### 4.6 Non-changes (explicit)
`shared/matmul.asm`, `shared/threads.asm`: none. `export_weights.py`: none.
Specials resolution, tokenizer spans, arena layout, FAST_Q8 attn block: none.
`.mixed_ptrs` sits outside all `%if FAST_Q8` bodies and `tp_matmul_kquant`
is unconditional in `threads.asm` — FAST_Q8=0 and BARE_METAL builds are
unaffected paths (verify at build step, §10 checklist).

## 5. Per-tensor dispatch (kind-word decode)

| Site | Today (homogeneous kept) | Mixed mode |
|---|---|---|
| Embed lookup/dequant (:866-917) | `CTX_EMB_TAG` | **unchanged** (Q4_K_M: tag 3 → `dequant_row_q6k`) |
| 3b QKV (:1057-1085) | 1 fused call, kind from q tag (field 0) | **3 calls**: q field0→buf_q M=q_dim; k field1→buf_k M=kv_dim; v field2→buf_v M=kv_dim; all K=dim, x=buf_xb |
| 3g o (:1323-1346) | field 3 (shr 6) | **unchanged** |
| 3h gate+up (:1361-1385) | 1 fused call, kind from gate tag (field 4) | **2 calls**: gate field4→buf_gate; up field5→buf_up; M=hidden, K=dim |
| down (:1393-1416) | field 6 (shr 12) | **unchanged** |
| LM head (:1438-1451) | `CTX_EMB_TAG` | **unchanged** |

Per-call decode copies the existing idiom and **reloads the word per tensor**
(`tp_matmul_kquant` clobbers caller-saved r9/r11): `rax=CTX_LAY_KINDS;
r9=[rsp+16]<<1; movzx r9d,word[rax+r9+1]; shr r9d,SHIFT; and r9d,3; add r9d,-1`
→ kind (2→1 Q4_K, 3→2 Q6_K); args `rdi=W=[rsp+slot], rsi=CTX_BUF_XB,
rdx=out, rcx=M, r8=K, r9=kind`. Outputs land in the same arena buffers
(buf_q/k/v and buf_gate/up are contiguous allocations, loader :634-644 and
`ALLOC_BUF` chain) — downstream 3c–3h sees identical layout. Mixed mode
splits unconditionally (correctness first); fusing when adjacent tags are
equal is a follow-up optimization (§10/Q2) that is result-identical because
matmul rows are independent (§7).

## 6. Alternatives considered and rejected

- **Per-layer offset table in file** (kind table grows by 8L bytes: cumulative
  offsets; loader base = table load): saves the 15.1 MB pad on 0.6B, but
  costs a new init validation loop mirroring the exporter's span chain
  (norms + align64 walk per layer), reworking the layers-extent check
  (:591-603), and changing `.layer_lp` base addressing — strictly more loader
  surface, and every external consumer must learn variable stride. Revisit
  only if padded size becomes a hard constraint (Q4).
- **Loader-derived cumulative bases** (compute spans from words at init into
  a bss table): needs a bounded bss array for unbounded `n_layers` (header
  only validates >0), same validation loop as above, plus forward loads.
  Rejected: padding keeps one invariant (`base = off + l×stride`) in loader,
  exporter, verify_ref, and ad-hoc tools.
- **Widened kind words (3-bit fields)**: unnecessary — the mix in scope is
  exactly {2,3}; WS2 tags 4–6 remain byte0-homogeneous by the frozen trick.
- **Version 4**: see §3. Functional delta ≈ zero; churn across asserting
  consumers is real. Rejected unless coordinator directs otherwise (Q1).

## 7. Back-compat analysis — verdict: PRESERVED

New loader × artifacts:

| Artifact | Result |
|---|---|
| v1/v2 (Q8_0) | Unchanged path; `CTX_MIXED` stored 0. |
| v3 homogeneous, flags bit32 clear (WS1; incl. WS5-specials-flag files) | Identical gate/stride/chain/dispatch execution; greedy outputs bit-identical (arguments below). |
| v3 WS2 (embed 4–6, zero words), bit32 clear | Unchanged WS2 branch and field-0→embed fallbacks. |
| v3 mixed, bit32 set | New mixed validation/strides/chain/dispatch (§4–5). |
| Degenerate: bit32 set but all words equal, fields ∈{2,3} | Mixed path; correct pointers (per-tensor decode of equal tags = homogeneous math) and identical results (below). |
| Corrupt: bit32 set with field 0/1 or embed ∉{2,3} | Clean `.err_bad_hdr` at kind gate. |

Old loader × new mixed artifact: version 3 passes, KQUANT passes, then
`.v3_hom_lp` compares every word to word 0 and rejects (0x3ABA ≠ 0x2AAA on
Q4_K_M) — **before** tokenizer/stride/weight spans are resolved, i.e. a clean
load failure with no partial decode, no crash. (Edge: a bit32 file whose
words happen to all be equal would load on the old binary too — its stride
math is then exactly right except the pre-existing embed-span laxity, R9.
Benign.)

Bit-identical argument (flag-clear files): the patch adds exactly (a) one
store to a new CTX field, (b) never-taken branches (`CTX_MIXED`==0), (c) one
fallthrough-equivalent `jmp` in forward. Same kernels, same fused call
structure, same pointer arithmetic ⇒ same floating-point results bit-for-bit.
Secondary assurance (not relied on): even the mixed path on an all-equal-word
file is result-identical, because `matmul_*_range` computes each output row
independently — splitting fused M=q+2kv into per-tensor calls (and different
thread-pool row partitioning) cannot change any row's sum.

Exporter: homogeneous inputs (any verbatim/requantize combination that
succeeds today) produce **byte-identical** files — flag bit clear, stride =
layer-0 span, padding branch inert, write order untouched. Old
`--allow-mixed` tooling artifacts (unloadable by design) are superseded, not
preserved; nothing shipped depends on them (artifacts are gitignored).

## 8. Exporter (`scripts/export_gguf.py`) and oracle (`scripts/verify_ref.py`)

Exporter semantics after the change (`requantize = --requantize-q4k and not
--verbatim`, existing :295 precedence kept):

| Input | Flags | Result |
|---|---|---|
| Homogeneous (all tags == embed) | as today | Byte-identical file (any mode). |
| Mixed {2,3}, `--verbatim` | +MIXED(32) | **Mixed-native**: verbatim bytes, padded uniform stride. NEW loadable artifact. |
| Mixed {2,3}, `--allow-mixed` (no verbatim) | +MIXED(32) | Same mixed-native file; runtime NOTE that the flag now means this (deprecation of the old "tooling-only" meaning; flag retained for compat). |
| Mixed {2,3}, neither | — | Refuse exit 2 (as today), updated message pointing at `--verbatim` / `--requantize-q4k`. |
| Mixed {2,3}, `--requantize-q4k` | as today | Homogeneous all-Q4 file, unchanged. |
| Any tag 4/5/6 mixed with 2/3, or embed ≥4 with mixed layers | — | Refuse loudly (cannot encode mixing in the WS2 zero-word scheme). Homogeneous WS2 unchanged. |

Mechanics: `mixed_native` predicate (not homogeneous ∧ not requantize ∧
(verbatim ∨ allow-mixed)); assert embed∈{2,3} and every decoded field
∈{2,3}; `_layer_span(l)` precompute mirroring the writer chain (norm
bytes + per-matrix `align64` relative walk — valid because layer starts are
64-aligned by `pad64`, making relative ≡ absolute alignment; asserted equal
to the written span per layer); `layer_stride = max(span)`; after each
layer's trailing `pad64`, write `stride − span` zero bytes. Kind words are
already computed correctly today (:285-287) — no change there. `flags |=
FLAG_MIXED` only when `mixed_native`; summary prints updated.

`verify_ref.py` oracle (currently v3-impossible, §2): parse
`off_kinds` from hdr[112:120] (separate `unpack_from`; existing tuple indices
untouched) and `mixed = version==3 && flags&32`; `_load_weights_v3` mirrors
the loader recipe — uniform-stride walk, norms, align64 chain, per-tensor
tag decode (field 0 → embed tag for storage), gate-mirror asserts (mixed ⇒
fields∈{2,3}; clear ⇒ words-equal ∨ WS2-zero-words). Matrices stored as
packed uint8 views + tag (zero-copy mmap); dequant via
`gguf_import.dequant_q4_k/dequant_q6_k` (WS1-verified vs asm kernels:
dequant max_abs 0.0, matmul ≤1.5e-6); `_matvec` dispatches v3 (dequant+`@`)
vs Q8 tuples at the 7 existing call sites; embed row dequantized per token;
lm-head dequantizes embed once and caches (≈622 MB f32 at 0.6B — test-only
cost, TODO note for 1.7B packed-on-demand; see sketch). Tolerance: harness
prints metrics without asserting thresholds; expect ~1e-5 abs vs asm from
accumulation-order differences — implementer confirms empirically.
`verify_q4k.py` (asm-only harness) needs no change; a mixed-artifact leg
there is an optional follow-up.

## 9. Worked example — Qwen3-0.6B-Q4_K_M (probe-verified)

Dims: dim 1024, hidden 3072, q_dim 2048, kv_dim 1024, head_dim 128, L=28,
vocab 151936. Embed Q6_K (tag 3): row 4×210=840 B × 151936 = 127,626,240 B ✓
probe. Layer kinds: mixed layers {0,1,2,5,8,11,14,17,20,23,24,25,26,27} →
`0x3ABA` = fields [2,2,3,2,2,2,3] (q4,k4,v6,o4,gate4,up4,down6); rest →
`0x2AAA` (all Q4_K). Recipe-order layer bytes (mixed): norms 9,216 +
q 1,179,648 + k 589,824 + v 860,160 + o 1,179,648 + gate 1,769,472 + up
1,769,472 + down 2,580,480 = **9,937,920** ✓ probe span; pure layer =
**8,856,576** ✓; Δ=1,081,344 = v (1024 rows×4 blk×66 B=270,336) + down
(1024×12×66=811,008). Mixed-native file: stride 9,937,920, layers region
278,261,760 B, content 263,122,944 B, zero-pad 15,138,816 B (14 pure layers).
Dispatch on a mixed layer: q/k Q4_K kernel, v Q6_K, o Q4_K, gate/up Q4_K,
down Q6_K; on pure layers all Q4_K (still via split calls in mixed mode).
1.7B: task context asserts the same `0x2AAA`/`0x3ABA` pattern; the in-tree
probe JSON covers 0.6B files only — implementer re-probes
(`scripts/gguf_layout_probe.py`) before quoting 1.7B numbers. The design is
shape-generic (no hardcoded dims anywhere).

## 10. Risks and open questions

Risks (R1 CTX discipline is the headline constraint): `CTX_MIXED@440` is an
append after specials 416–436 with `CTX_SIZE 440→448`; offsets 216–375
(arena-reloc region), 392–436, and `CTX_QK_NORM@408` are untouched; the only
`CTX_SIZE` consumer is the `resb` in `transformer.asm`, and all TUs include
the same `constants.inc`. No external struct mirrors the CTX layout
(verify_ref reads the file, not g_ctx). R2 Register/stack audit for
`.mixed_ptrs`: rax cursor survives `blk_bytes_of_tag` (callee preserves rax;
verified :1619-1647 — sketch mirrors push/pop idiom anyway); rcx clobbered
per call (rows/stride recomputed after); r10d (word) and r13 (stride) are
untouched by the callee; `[rsp]` slots reused identically; no net stack
pushes (push/pop pairs balanced); split `tp_matmul_kquant` calls sit at the
same nesting/alignment as the fused calls they replace. Compile-check under
FAST_Q8=1/0 and BARE_METAL (paths are outside `%if` bodies — R2 check step).
R3 Perf: mixed mode runs 7 tp calls/layer instead of 4 fused groups, and the
scalar-unpack Q6_K kernel now serves embed/lm-head (every token) + v/down on
14 layers — expect slower than the requantized all-Q4 artifact (WS1 native
all-Q4: 11.82 tok/s @−t4). Correctness-first; fuse-when-tags-equal and Q6_K
vectorization are follow-ups. No performance claim is made by this design.
R4 Exporter `_layer_span` mirror drift vs writer pad64s: mitigated by the
per-layer assert (written span == precomputed) and loader extent/minpay
checks; the relative≡absolute alignment argument (layer starts 64-aligned)
is asserted, not assumed silently. R5 Gate completeness: mixed branch must
precede WS2/hom branches and reject embed∉{2,3} / fields∉{2,3} — otherwise
`tp_matmul_kquant`'s unknown-kind→Q6_K default (`threads.asm:550`) silently
misdecodes. R6 Padding waste (+5.4% layers @0.6B) — demand-paged zeros,
RSS-neutral; recompute for 1.7B. R7 `--allow-mixed` meaning change — update
`native-q4k-report.md` references at merge. R8 Oracle RAM/time (cached f32
embed; per-call dequant) — test-only. R9 Pre-existing homogeneous
embed≠layer embed-span laxity (§4.4) — intentionally left on the frozen
path. R10 `n_layers` guards unchanged (kind-table span check 1+2L shared).

Open questions for the coordinator (smallest next step each):
- **Q1 Flag bit (recommended) vs version 4?** Delta if v4: accept 4 beside 3
  at `transformer.asm:134`, `CTX_MIXED := (version==4 || flag)`, exporter
  writes 4 for mixed. Pick before implementation.
- **Q2 Fuse-when-tags-equal in mixed mode now or later?** Recommended: later
  (pure opt; results identical either way).
- **Q3 `--allow-mixed` retained as mixed-native alias?** Recommended: yes.
- **Q4 Is +5.4% padding acceptable, or do you want the offset-table design?**
  Recommended: accept padding; offset table is a bigger diff (§6).
- **Q5 WS2-mixed (tags 4/5/6 intermixed with 2/3) out of scope?** Design
  refuses it loudly; confirm.
- **Q6 Fill the 412–415 CTX hole instead of growing CTX_SIZE?** Recommended:
  no (append discipline); one-line change if directed.

Implementation checklist: apply sketch (constants → transformer → exporter →
verify_ref); build FAST_Q8=1/0; export Q4_K_M `--verbatim` and audit vs GGUF
(words/spans/stride/flag/verbatim byte-equality/zero pads); regression —
homogeneous re-export byte-identical to pre-change exporter output on the
same input, old v3 file loads with unchanged greedy/`--dump-logits` output,
`test_q4k`/`test_math` green; mixed file vs verify_ref oracle
(`--compare-asm`); negatives — mixed file on old binary fails cleanly,
field=1 / embed=4 mixed files rejected at load; probe 1.7B; any tok/s only
serial + idle-gated per host rules.
