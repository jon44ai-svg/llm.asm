# WS4 patch map — no-QK-norm branch (PREP, staged, no code edits)

Status: **STAGED / blocked on WS1 merge.** This doc is the complete patch map
for the Wave-2 WS4 implementation. No engine code was edited for this prep.
Worktree: `/home/jon/.commandcode/worktrees/llm.asm/ws4-noqk`
(branch `worktree-ws4-noqk`, baseline commit `44d7526` "Baseline snapshot for
10-worktree program"). All line numbers below were verified by direct read on
that baseline (`awk NR` ranges + `grep`), **not** copied from the extension
plan — the plan's line numbers predate the v3 loader landing in the baseline
and are stale by ~+120–170 lines (mapping in §3). **Re-grep every anchor at
implementation time**: WS1's merge (v3 format freeze) lands first and will
shift lines again, especially in `shared/transformer.asm` and
`scripts/export_weights.py`, which WS1 also owns.

Sources read for this map:

- Plan: `~/.commandcode/plans/cpu-inference-10-agent-worktrees.md` WS4 section
  (incl. the Qwen2.5 failure-control reasoning) + `docs/cpu-inference/requests-log.md`
  WS4 demotion entry (Qwen2.5 = failure-case control only).
- `docs/cpu-inference/llmasm-extension-plan.md` §1 A–C (blockers), §2
  (candidates), §3 (implementation sketch steps 1–7).
- `shared/transformer.asm` (1470 lines: loader `model_init` 72–672,
  `.layer_lp` recipe 817–922, §3c 958–991), `shared/constants.inc` (181 lines),
  `scripts/export_weights.py` (382 lines), `scripts/verify_ref.py` (458 lines),
  `scripts/export_gguf.py` (v3 exporter, for the follow-on note in §4),
  `shared/tokenizer.asm` `tok_build_chat_prompt` 147–219,
  `01-qwen3-inference/main.asm` (`--raw` plumbing, EOS stop, `--dump-logits`),
  dashboard schema `docs/cpu-inference/progress/dashboard-format.md` (main tree).

Unchanged-context facts the patch relies on (all verified in source):
`HDR_FLAG_QK_NORM = 2` (`shared/constants.inc:47`) is **written** by both
exporters (`scripts/export_weights.py:327`, `scripts/export_gguf.py:223`) and
**never read** by the loader — the loader tests only `HDR_FLAG_KQUANT`
(`transformer.asm:135`) and `HDR_FLAG_FP16_SCALES` (`:146`). The format already
carries the branch bit; WS4 is loader + gates + exporter emits, no format break,
no kernel edits (`matmul.asm` / `math.asm` / `threads.asm` untouched).

---

## 1. `CTX_QK_NORM` offset proposal vs current constants

### 1.1 Current `g_ctx` tail (post-baseline, `shared/constants.inc:121–181`)

The struct is **contiguously packed with zero gaps** from offset 0 to
`CTX_SIZE = 408` (verified by enumerating every `%define CTX_*` and checking
each offset equals the previous field's end). There is no spare slot anywhere
≤ 391 — the extension plan §3.1 musing ("use a free slot ≤391", written
pre-v3) is obsolete: offsets 384/392/396/400 are now taken by the v3 fields.
Tail layout:

| Offset | Field | Width | Notes |
|---:|---|---:|---|
| 368 | `CTX_BUF_PROBS` | 8 | last of the 20 `CTX_BUF_*` arena pointers (216–368) |
| 376 | `CTX_FP16_SCALES` | 4 | uint32 flag (v1/v2 scale mode) |
| 380 | `CTX_SCALE_SHIFT` | 4 | uint32 (3 = fp32, 4 = fp16) |
| 384 | `CTX_TOK_BYTES_END` | 8 | ptr, one past mapped file |
| 392 | `CTX_WEIGHT_KIND` | 4 | uint32: 0 = Q8_0 (v1/v2), 1 = v3 K-quant (WS1) |
| 396 | `CTX_EMB_TAG` | 4 | uint32 embed tag (v3) |
| 400 | `CTX_LAY_KINDS` | 8 | ptr to per-layer tag words (v3) |
| 408 | `CTX_SIZE` | — | `g_ctx: resb CTX_SIZE` (`transformer.asm:1470`) |

Note the stale comment at `constants.inc:121` still says "256 bytes in .bss"
(actual 408) — fix opportunistically in the implementation patch, do not
create a separate churn commit for it.

### 1.2 `CTX_SIZE` reference audit (grep over `shared/`, `01-qwen3-inference/`, `02-baremetal-os/`)

Exactly **two** references exist, both symbolic:

- `shared/constants.inc:181` — `%define CTX_SIZE 408` (definition)
- `shared/transformer.asm:1470` — `g_ctx: resb CTX_SIZE` (allocation, `.bss`, `alignb 64`)

No hard-coded `408`, no `sizeof` equivalent, no memcpy/init-loop sized by the
literal, anywhere in asm or Python. Every consumer (`main.asm`,
`tokenizer.asm`, bare-metal `kernel.asm`) reaches `g_ctx` via `extern g_ctx`
+ symbolic `CTX_*` offsets only. Consequence: an **append** (new field after
offset 400, bump `CTX_SIZE`) shifts **zero** existing fields and touches
exactly the two lines above — compile-time safe across all three binaries
(Linux ×2, bare-metal) that include `constants.inc`.

One hard constraint on placement: the arena-relocation loop
(`transformer.asm:624–631`) walks `CTX_BUF_X` (216) upward for a hard-coded
**20** entries (`mov edx, 20`). The new field must **not** be inserted inside
216–375 (the `CTX_BUF_*` run) or that loop relocates the flag as a pointer.
Append-after-400 placement avoids the run entirely; the count 20 stays correct.

### 1.3 Proposal (recommended): append at 408, `CTX_SIZE` 408 → 416

```nasm
%define CTX_QK_NORM       408         ; uint32: 1 = Q/K RMSNorm present (Qwen3),
                                      ;         0 = no QK-norm (Llama/Qwen2/SmolLM2)
%define CTX_SIZE          416
```

- **Width: uint32**, mirroring the existing flag fields `CTX_FP16_SCALES`
  (376) / `CTX_WEIGHT_KIND` (392), both written with `mov [rbx+...], ecx` and
  tested with `cmp dword [...], 0`. Gates in §3 use the same idiom. Values are
  only 0/1; a qword field buys nothing.
- **`CTX_SIZE` 416, not 412**: keeps `CTX_SIZE % 8 == 0` (408 was divisible by
  8; 412 would break the invariant for any future 8-byte field appended after).
  Bytes 412–415 are reserved padding. The 8-byte `.bss` growth is inert.
- **Shifts: none.** Every existing offset 0–407 is unchanged. This is the
  extension plan §3.1 conclusion ("add new field at the end and update
  `CTX_SIZE`") and the 10-agent plan's WS4 wording ("append before `CTX_SIZE`,
  bump it"), confirmed against the post-baseline constants.

### 1.4 Rejected alternative: insert at 392 (shift the v3 fields)

Inserting `CTX_QK_NORM` at 392 would shift three fields:

| Field | Now | After insert |
|---|---:|---:|
| `CTX_WEIGHT_KIND` | 392 | 400 |
| `CTX_EMB_TAG` | 396 | 404 |
| `CTX_LAY_KINDS` | 400 | 408 |
| `CTX_SIZE` | 408 | 416 |

All references are symbolic so it would *compile*, but it churns exactly the
fields WS1's v3 work owns and guarantees a merge conflict in the hottest tail
of `constants.inc` for zero benefit. Rejected. (Inserting anywhere in the
216–375 pointer run is worse — see the relocation-loop warning in §1.2.)

### 1.5 Semantics and default

- `1` = per-head QK-Norm present (Qwen3 family, v1/v2/v3 as exported today);
  `0` = absent (Llama/Qwen2/SmolLM2/SmolLM).
- `.bss` is zero-initialised, so the field defaults to 0 ("absent") before the
  loader runs. That default is **wrong-direction for Qwen3**: if any loader
  path forgot to store the flag, Qwen3 would silently skip its QK-Norm and
  corrupt Q/K. §2 therefore stores the flag on **every** version path
  (single common store after `.ver_done`), never relying on the zero default.

---

## 2. Loader: `HDR_FLAG_QK_NORM` read point (`shared/transformer.asm`)

Current version dispatch (`model_init`, lines 122–158):

- `:124–132` magic + version ∈ {1,2,3} check (`eax` = version survives into
  `.ver_ok`).
- `:133–142` v3 arm: requires `HDR_FLAG_KQUANT` (`:135`), stores
  `CTX_WEIGHT_KIND=1`, `CTX_FP16_SCALES=1`, `CTX_SCALE_SHIFT=4`, calls
  `matmul_set_fp16(1)`, then `jmp .ver_done`.
- `:143–157` `.ver_ok` (v1/v2): `CTX_WEIGHT_KIND=0`, derives fp16/fp32 scale
  mode from `HDR_FLAG_FP16_SCALES` (`:146–152`, the pattern to mirror), stores
  `CTX_SCALE_SHIFT`, calls `matmul_set_fp16`, **falls through** to `.ver_done`.
- `:158` `.ver_done:` — both arms converge here, before the `CTX_MMAP_BASE`
  store at `:160`.

**Read point (single site):** insert immediately after the `.ver_done:` label
(current line 158), i.e. between `:158` and `:160`. Sketch mirroring the
`HDR_FLAG_FP16_SCALES` idiom at `:145–152`:

```nasm
.ver_done:
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_QK_NORM
    setnz   cl
    mov     [rbx + CTX_QK_NORM], ecx
    mov     [rbx + CTX_MMAP_BASE], r15
    ...
```

Why here and not in `.ver_ok` (the extension plan §3.2's "~line 129" sketch):

- A store only in `.ver_ok` would miss the v3 arm entirely (`jmp .ver_done`
  at `:142` skips it): a Qwen3 v3 artifact would leave `CTX_QK_NORM = 0` (the
  `.bss` default, §1.5) and the §3 gates would skip QK-Norm on a model that
  has it — a silent WS1 regression. The common store after `.ver_done` covers
  v1, v2 **and** v3 in one place. (Duplicating the store in both arms is the
  only other correct option; the common store is strictly smaller.)
- `r15` (mmap base) and `rbx` (`g_ctx`) are both live here on Linux **and**
  bare-metal paths (bare-metal sets `r15 = base ptr` at `:83`); no
  path-specific code needed.
- Ordering is safe: nothing between `.ver_done` and the first `CTX_QK_NORM`
  consumer (the minimum-payload check, §2.1) depends on the flag being unset.

`HDR_FLAGS` is `dword` at header offset 60 (`constants.inc:66`); the flag bit
is `2` (`:47`). No other loader validation is needed for the flag itself —
unknown bits are already tolerated by the existing `test` idiom.

### 2.1 Companion site: minimum one-layer payload check (lines 451–492)

The loader's layer-span sanity check computes the minimum payload
**unconditionally assuming 4 norm vectors**:

```nasm
451:    ; Minimum one-layer payload (pad64 is a no-op when row strides are 64-aligned).
452:    mov     r11, [rbx + CTX_DIM]
453:    add     r11, r11                    ; 2*dim (in_norm + post_norm)
454:    add     r11, [rbx + CTX_HEAD_DIM]
455:    add     r11, [rbx + CTX_HEAD_DIM]   ; + 2*head_dim (q_norm + k_norm)
456:    shl     r11, 2
```

…then adds the 7 matrix sizes and errors if the total exceeds
`CTX_LAYER_STRIDE` (`:491–492`). For a no-QK-norm artifact the true payload
is `2*head_dim*4` bytes smaller, so the unconditional check *overestimates*
the minimum and still passes — safe, but loose (a corrupt stride inflated by
less than `2*head_dim*4` would slip through). Recommended (small, same patch):
zero the two head-dim adds when the flag is clear, e.g. wrap `:454–455` in
`cmp dword [rbx + CTX_QK_NORM], 0 / je skip`. The flag is already stored by
then (§2 read point precedes `:451`), so the conditional is available.
If skipped for minimality, record it as a known-loose check — not a blocker.

No other loader site assumes QK-Norm: shape gates (`:176–236`, multiples of
32, `Q8_MAX_K`, GQA ratio) are norm-agnostic, and `q_dim`/`kv_dim` derivation
(`:224–236`) is generic over `head_dim` (SmolLM2 15×64=960, Qwen2.5 14×64=896
both pass, per extension plan §1H/§2).

---

## 3. Forward gates: layer recipe + §3c (current lines)

Extension-plan line numbers are stale post-baseline. Current anchors
(verified on `44d7526`):

| Site | Extension plan (stale) | **Current (`transformer.asm`)** |
|---|---|---|
| `.layer_lp` recipe (11 pointers) | 680–743 | **817–922**; norm-pointer core **822–839** |
| §3c QK-Norm loops | 763–796 | **958–991** (q: 959–975, k: 977–991) |
| Loader flag read | ~129 | **after 158** (`.ver_done`) |
| Min-payload check | — | **451–492** |

Stack locals for the recipe are at `[rsp+24]` (in_norm), `+32` (q_norm),
`+40` (k_norm), `+48` (post_norm), `+56…+104` (q/k/v/o/gate/up/down projs)
— declared in the comment block at `:727–744`. The two norm slots `+32/+40`
stay allocated in the no-QK branch (stored 0, §3.1); no stack-layout change.

### 3.1 Layer-pointer recipe gate (lines 822–839)

Current core (in_norm → post_norm → first matrix):

```nasm
826:    mov     [rsp + 24], rax             ; in_norm
827:    mov     rcx, [rbx + CTX_DIM]
828:    shl     rcx, 2
829:    add     rax, rcx                    ; rax = in_norm + dim*4
830:    mov     [rsp + 32], rax             ; q_norm
831:    mov     rcx, [rbx + CTX_HEAD_DIM]
832:    shl     rcx, 2
833:    add     rax, rcx
834:    mov     [rsp + 40], rax             ; k_norm
835:    add     rax, rcx
836:    mov     [rsp + 48], rax             ; post_norm
837:    mov     rcx, [rbx + CTX_DIM]
838:    shl     rcx, 2
839:    add     rax, rcx                    ; rax = q_proj (pre-ALIGN64 at :867)
```

Gate sketch — branch once on the flag; the no-QK path stores `post_norm`
directly at the in_norm end and zeroes the two unused slots:

```nasm
    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx                    ; rax = in_norm + dim*4
    cmp     dword [rbx + CTX_QK_NORM], 0
    je      .no_qk_recipe
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_norm
    jmp     .recipe_post_done
.no_qk_recipe:
    mov     qword [rsp + 32], 0         ; unused when §3c is gated off
    mov     qword [rsp + 40], 0
    mov     [rsp + 48], rax             ; post_norm = in_norm + dim*4
.recipe_post_done:
    mov     rcx, [rbx + CTX_DIM]        ; existing :837-839 continues here
    shl     rcx, 2
    add     rax, rcx
```

Notes:

- **Branch, don't do arithmetic skipping.** Computing
  `skip = (1-qk) * 2*head_dim*4` would need a multiply and obscure the
  layout; a `cmp/je` pair matches the file's existing idiom
  (`cmp dword [rbx + CTX_WEIGHT_KIND], 0 / jne ...` at `:843`, `:885`, …).
- Zeroing `[rsp+32/+40]` in the absent branch is deliberate insurance: §3c
  is gated (§3.2) so the slots are never read, but a zeroed stale slot turns
  any future gate-ordering bug into a loud null-deref instead of silently
  norming Q/K with last layer's pointer. Cost: 2 instructions/layer.
- Everything downstream follows automatically: the `ALIGN64 rax` before
  `q_proj` (`:867`) and the chained q/k/v/o/gate/up/down offsets
  (`:867–922`) are all relative to `post_norm + dim*4`. The fused QKV
  (`:932–956`) and gate+up (`:1226–1246`) matmuls assume q/k/v and gate/up
  are physically contiguous in the file — exporter side, norms are written
  back-to-back with **no** `pad64` between them (`export_weights.py:288–291`),
  and `pad64` appears only before each matrix (`:304`); omitting the two norm
  writes (§4) therefore keeps loader and exporter in lockstep with no padding
  substitution. Do **not** "balance" the omission with padding — that would
  desync `post_norm`.
- `rcx` is clobbered in both arms before `:843` recomputes strides; no live
  value crosses the branch.

### 3.2 §3c QK-Norm gate (lines 958–991)

Current structure: one entry block sets `r12 = buf_q`, `r13 = n_heads`,
`r14 = head_dim*4` (`:959–962`), q loop (`:965–975`, weight ptr `[rsp+32]`
at `:968`), then k block reuses `r12/r14` with `r13 = n_kv_heads`
(`:977–991`, weight ptr `[rsp+40]` at `:984`). **One** gate at §3c entry
covers both loops — they and nothing else sit between `:958` and `:991`:

```nasm
958:    ; --- 3c. QK-Norm (RMSNorm per head over head_dim, in-place) ---
    cmp     dword [rbx + CTX_QK_NORM], 0
    je      .knorm_done                 ; new: target = fallthrough after k loop
    mov     r12, [rbx + CTX_BUF_Q]
    ... existing q loop (:959-975) and k loop (:977-991) unchanged ...
.knorm_done:
993:    ; --- 3d. Split-half RoPE on Q and K ---
```

(Implementation detail: point the `je` at the existing `.knorm_done` label
at `:991` — it is already the fallthrough into §3d; no new label strictly
required, though a `.qk_done` alias improves readability. The q-loop's own
`.qnorm_done` at `:975` must **not** be the target — it falls into the k
loop setup.)

- One gate vs the extension plan's per-loop wrap: behaviorally identical for
  every known model (QK-Norm is present for both Q and K or neither;
  asymmetric q-only/k-only models do not exist in the candidate set).
  A single entry gate is smaller and cannot half-apply. Per-loop gates are
  the fallback only if a future arch needs asymmetry — YAGNI now.
- Register safety: the loops clobber `r12–r14`; skipping preserves
  `r12 = dim_stride` (set `:846–849`) / `r14` from the recipe. Verified no
  consumer between `:991` and §3d/§3e reads `r12–r14` expecting the clobbered
  values (`r12` is reloaded at `:1033` FAST_Q8 / `:1090` legacy; `r14` at
  `:1019`). RoPE (§3d, `:993–1006`) is independent of the flag and runs
  either way.
- Update the `:958` comment and the stack-local comments (`:732–733`) in the
  implementation patch ("q_norm = 0 when CTX_QK_NORM==0").

**Total asm delta:** ~6 lines (loader store) + ~10 lines (recipe branch) +
2 lines (§3c gate) + optional ~3 lines (min-payload conditional) ≈ the
extension plan's "~30 lines of asm" estimate, no kernel edits.

---

## 4. Exporter conditional + detection recommendation (`scripts/export_weights.py`)

### 4.1 Current unconditional sites

| Site | Lines | Behavior today |
|---|---|---|
| Config reads | 230–239 | `head_dim = cfg["head_dim"]` (`:235`) — **KeyError** on SmolLM2/Qwen2.5 configs, which omit `head_dim` |
| Norm reads+writes | 277–291 | unconditional `q_norm`/`k_norm` safetensors reads (`:279–280`), shape asserts (`:284–285`), writes (`:289–290`) — KeyError if tensors absent |
| Flags | 327 | `FLAG_QK_NORM` always OR-ed in |
| EOS hardcode | 328–329 | `eos_1=151645, eos_2=151643` (Qwen3 ids) — **WS5 scope, see §4.3** |

### 4.2 Recommended change: probe tensor presence (ground truth), emit flag

Detection must answer "does this checkpoint's safetensors contain per-layer
`self_attn.q_norm.weight`?" That is observable directly from the header dict
already loaded (`hdr` from `load_safetensors_header`, `:243`) — no arch-name
parsing. Sketch:

```python
# after cfg reads (:239), alongside head_dim derivation:
if "head_dim" in cfg:
    head_dim = int(cfg["head_dim"])
else:  # Llama/Qwen2 derive it: hidden_size / num_attention_heads
    assert dim % n_heads == 0, ...
    head_dim = dim // n_heads

# probe once (layer 0), assert uniform across layers:
probe = f"model.layers.0.self_attn.q_norm.weight" in hdr
has_qk = probe and f"model.layers.0.self_attn.k_norm.weight" in hdr
# (assert q/k presence agree, and spot-check last layer matches)

# per layer (:277-291):
out.write(in_norm...)
if has_qk:
    out.write(q_norm...); out.write(k_norm...)
out.write(post_norm...)          # NO pad64 substitute — see §3.1

# flags (:327):
flags = (FLAG_TIED_EMB if tie_emb else 0) \
      | (FLAG_QK_NORM if has_qk else 0) \
      | (FLAG_FP16_SCALES if use_fp16 else 0)
```

And print the detected mode in the completion banner (`:362–368`) so the
export log records which layout was emitted (`qk_norm=present/absent`).

**Arch-detect vs flag vs explicit CLI — recommendation: tensor-probe in the
exporter, header flag on the wire, loader trusts the flag only.**

- *Arch-name detection* (`config.json architectures` ∈ {LlamaForCausalLM,
  Qwen2ForCausalLM} ⇒ absent) is brittle string-matching that duplicates a
  fact directly observable in the tensor list, and breaks on fine-tunes /
  custom classes that keep the tensors but rename the arch (or vice versa).
- *Explicit `--no-qk-norm` CLI as the only switch* puts the burden on the
  operator and can silently desync from the tensors (flag cleared but tensors
  written, or vice versa → loader walks garbage). If a CLI is wanted at all,
  make it `--qk-norm {auto,present,absent}` defaulting to `auto`, with
  present/absent **asserted against the probe** (fail loud on mismatch).
  Auto-only is acceptable for the first gate; the assert-guarded override is
  a small addition.
- *Header flag as the loader contract* is already the format's design
  (`HDR_FLAG_QK_NORM` exists and both exporters write it); the loader cannot
  see arch strings in an `.asmbin` at all, so flag-driven gating (§2/§3) is
  the only workable engine side. Probe→flag keeps exporter truth and wire
  truth identical by construction.

Head-dim derivation is a prerequisite fix in the same patch (either target
crashes at `:235` today): `dim // n_heads` gives 64 for both SmolLM2
(960/15) and Qwen2.5 (896/14). Also assert the derived/explicit value is
consistent with `q_proj` shapes at `:295–298` (existing asserts already do
this downstream).

Tied-embedding scope note: both gate models are `tied=true` (extension plan
§2), and the exporter verifies embed==lm_head when tied (`:260–265`). The
loader still assumes tied unconditionally (lm_head uses `CTX_EMB_PTR`,
`transformer.asm:1295`; `CTX_LM_HEAD_PTR` is never populated) — WS4 must not
claim untied support; an untied checkpoint exported through this path would
produce a wrong-but-loadable artifact. Out of scope (extension plan §3
"Explicitly not"), recorded here so the gate report doesn't overclaim.

### 4.3 EOS/specials interaction (WS5 owns it — flag the dependency)

`eos_1/eos_2 = 151645/151643` (`:328–329`) are wrong for SmolLM2 (true EOS
`2` / im_end `2`). The loader/engine stop logic compares generated ids
against header EOS (`main.asm:636–639`), so with WS4 alone a SmolLM2 decode
would not stop at its true EOS — it runs to the `-n` cap. This does **not**
invalidate the WS4 gate if the gate compares **prefill logits**
(`--dump-logits`, §6) at a fixed token count before EOS matters, but the
implementation report must state it. WS5 (per-model EOS/specials from
`tokenizer_config.json`) merges after WS4; sequence the `:327` flags hunk
(WS4) before the `:328–329` EOS hunk (WS5) to avoid a same-line collision —
coordinator to merge in that order.

### 4.4 Follow-on: v3 GGUF exporter mirrors the same bug

`scripts/export_gguf.py` (WS1-owned, v3 packed blocks) asserts and copies
`attn_q_norm`/`attn_k_norm` unconditionally (`:175–178`, `:198–199`) and
always sets `FLAG_QK_NORM` (`:223`). The Q8_0 safetensors gate (§6) does not
need it, but a future v3 no-QK artifact (e.g. SmolLM2 Q4_K_M GGUF, present
locally — §6.2) needs the identical conditional there: probe
`blk.{l}.attn_q_norm.weight` presence, skip both copies, clear the flag.
List as WS4 phase-2 / WS1-coordinated follow-on; do not block the Q8_0 gate
on the v3 exporter.

---

## 5. `verify_ref.py` no-QK-norm mode (lands FIRST)

The Python oracle must parse a no-QK artifact before any asm claim is
trusted (extension plan §3 step 7; 10-agent plan: "verify_ref no-QK mode
**first**"). It is also the only WS4 deliverable testable **before** the WS1
merge freeze — it touches no hot asm files. Current unconditional sites:

| Site | Lines | Behavior today |
|---|---|---|
| Header unpack | 35–61 | `flags` parsed (`:54`) but only fp16 bit used (`:63`); version assert `∈ (1,2)` (`:37`) rejects v3 (WS1/WS2 scope, not WS4) |
| Weight parse | 107–143 | `q_norm`/`k_norm` read + `pos` advanced (`:115–118`) and stored (`:132–133`) unconditionally |
| Forward | 232–274 | `rmsnorm(q, L["q_norm"])` / `rmsnorm(k, ...)` (`:240–241`) unconditionally |
| Prompt | 176–181, 311–323 | `format_chat_prompt` hardcodes Qwen3 ids (151644/…); no raw mode |

Design (flag-driven; no new file, mirrors the asm semantics exactly):

```python
# __init__, next to :63:
self.qk_norm = bool(self.flags & 2)   # FLAG_QK_NORM

# _load_weights (:113-120):
if self.qk_norm:
    q_norm = ...count=head_dim...; pos += head_dim*4
    k_norm = ...count=head_dim...; pos += head_dim*4
else:
    q_norm = k_norm = None            # pos does NOT advance; post_norm follows in_norm
# dict keys "q_norm"/"k_norm" retained (None) for consumer compatibility

# forward_token (:239-241):
if self.qk_norm:
    q = self.rmsnorm(q, L["q_norm"], self.rms_norm_eps)
    k = self.rmsnorm(k, L["k_norm"], self.rms_norm_eps)
```

Requirements:

1. **Qwen3 path bitwise unchanged.** With flag=1 the parse offsets, dict
   contents and forward float ops/order are identical to today, so the
   existing Qwen3-0.6B check (vs PyTorch / vs asm, `:336–452`) must reproduce
   pre-patch numbers exactly. Capture the baseline top-5/gen-ids from the
   unpatched oracle on the local Qwen3 artifact **before** editing, then
   diff after (regression proof for the "lands first" step).
2. **Raw prompt mode for the SmolLM2 gate.** `format_chat_prompt` (`:176`)
   would feed Qwen3 special ids to SmolLM2 and invalidate the comparison.
   Add a `--raw` flag to `main()` (`:311–320`) selecting
   `prompt_ids = model.encode_bpe(args.prompt)` — the exact analogue of
   `tok_build_chat_prompt` raw branch (`tokenizer.asm:169–178`). Chat-mode
   SmolLM2 prompt building is WS5, not this patch.
3. **Gate on prefill logits, not EOS-terminated generation.**
   `generate_greedy` (`:276–298`) stops on header `eos_1/eos_2`; pending WS5
   those are wrong for SmolLM2 (§4.3). The no-QK gate compares
   `prefill_logits` (`:286`, already returned) and a fixed-length greedy
   prefix, using the existing `metrics()` helper (`:301–308`:
   max_abs / mean_abs / cosine) plus top-1 match. Set the numeric pass band
   from a same-day Qwen3 control run through the identical harness (asm vs
   ref should agree to float-associativity noise; record the observed band
   rather than inventing a threshold in this prep doc).
4. **Tokenization equivalence must be proven, not assumed.** The gate feeds
   the same prompt string to asm (`--raw`, its BPE over the exported blob)
   and to `verify_ref` (`encode_bpe` over the same blob) — but the llama.cpp
   baseline (§6) tokenizes from the GGUF's own tokenizer. Compare the
   printed `PROMPT_TOKENS` (asm stderr parse precedent at `:412–414`) across
   all three paths; a token-id mismatch is a tokenizer/export bug (§1G
   assumption), not a layout-branch bug, and must be bisected as such.

Exit criteria for this step alone (pre-WS1-merge-safe): patched oracle runs
the Qwen3 regression identically **and** parses/forwards a no-QK artifact
produced by the §4 exporter (which needs no asm changes to exist — only to
run in the engine). Estimated ~30 lines (extension plan §3), single file.

---

## 6. Gate sequence and local input inventory

### 6.1 Gate order: SmolLM2 `--raw` first; Qwen2.5 failure-control only

Reasoning (10-agent plan WS4 + extension plan §2 correction + requests-log
demotion): SmolLM2-360M-Instruct is the user-facing target (best sub-0.6B
battery score, 6/10). Its only WS4-relevant complications beyond the layout
branch are its specials (im_start/im_end = 1/2) — and `--raw` bypasses the
chat template entirely (`tokenizer.asm:169–178`; extension plan §1E), so a
raw-mode prefill-logits comparison isolates exactly the A+B change
(recipe + §3c gate) and nothing else. Qwen2.5-0.5B shares Qwen3's specials
(151644/151645), the same derived `head_dim` 64 and tied embeddings, but is
older, already measured slower than Qwen3-0.6B with no quality win, and
explicitly not an end product — a Qwen2.5 pass adds no information the
SmolLM2 pass doesn't already give. Its sole value is bisection **on
failure**: both fail ⇒ branch bug; Qwen2.5 passes + SmolLM2 fails ⇒
SmolLM2-specific (49,152-vocab tokenizer, 15/5 GQA shapes). (The extension
plan §3's "prove on Qwen2.5 first" ordering is superseded by this reasoning;
§2 itself says Qwen2.5 is "skippable if the branch is implemented generically
and tested directly on SmolLM2 `--raw`" — §3 of this map is that generic,
flag-driven implementation.)

Staged sequence (implementation phase, post-WS1-merge; **none of this was run
in prep** — no benchmarks, no downloads):

0. **Oracle first** (§5): land `verify_ref` no-QK + `--raw`; Qwen3 regression
   identical to pre-patch baseline.
1. **Asm patch** on the merged WS1 tree: `constants.inc` append (§1.3),
   loader store (§2), recipe gate (§3.1), §3c gate (§3.2), optional
   min-payload conditional (§2.1). Re-grep anchors first (WS1 shifts lines).
2. **Exporter patch** (§4.2): head-dim derivation + tensor-probe conditional
   + flag emission. Export SmolLM2 BF16 → Q8_0 `.asmbin` (needs blocker B1
   cleared). Loader must accept it (`model_init` success path).
3. **SmolLM2 `--raw` gate:** asm run `--raw` with `--dump-logits` +
   `--print-tokens` (flags exist: `main.asm:602` dump, `:950` `--raw`),
   fixed `-n`; compare dumped prefill logits vs `verify_ref --raw` ref
   logits (`metrics()`: top-1, cosine, max_abs) **and** vs llama.cpp on the
   local SmolLM2 GGUF with token-identical prompt (§5.4). Serial, idle host
   (load < 0.2, `free -m` checked — standing bench protocol; never concurrent).
4. **On PASS:** skip Qwen2.5; record the skip + reason in the implementation
   report. **On FAIL:** export Qwen2.5-0.5B (blocker B2), repeat step 3,
   bisect per the table above before debugging further.
5. **Qwen3 regression:** Qwen3-0.6B chat-mode smoke (flag=1 path) + existing
   `make check` — proves the gates are inert for the supported model.
   Coordinator runs serial verification at integration (never two benchmarks
   concurrently on this 4-core/6 GiB box).

### 6.2 Local input inventory (read-only `ls` of the MAIN tree, 2026-12-12)

Main tree: `/home/jon/code/withcursor/llm.asm/models/` (read-only inspection;
the ws4 worktree itself has **no** `models/` directory — it is untracked/
gitignored, so implementation runs must either point at main-tree paths or
copy artifacts into the worktree's ignored `models/`; copying into the
worktree keeps `git status` clean, writing to the main tree is forbidden).

Present (usable):

| Artifact | Size | Use in WS4 gate |
|---|---:|---|
| `models/gguf/SmolLM2-360M-Instruct-Q4_K_M.gguf` | 259M | llama.cpp baseline logits for step 3 (tokenizer inside GGUF) |
| `models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf` | 469M | llama.cpp baseline **only if** step 4 failure-control is triggered |
| `models/qwen3-0.6b-bf16/` (config+safetensors+tokenizer.json) | 1.5G | §5 step-0 regression oracle input |
| `models/qwen3-0.6b-q8_0.asmbin` | 614M | §5/§6.1 step-5 regression artifact (flag=1 control) |

Missing — named download blockers (coordinator-approved download required;
**not** fetched in prep; check real C: free space first — handoff warns WSL
`df` overstates free space, C: was ~2.19 GB free at handoff):

- **B1 (blocks the gate): SmolLM2-360M-Instruct BF16 safetensors directory**
  (`config.json` + `model.safetensors` + `tokenizer.json`, HF
  `HuggingFaceTB/SmolLM2-360M-Instruct`). Only the Q4_K_M GGUF is on disk;
  `export_weights.py --model-dir` (§4) cannot run without safetensors. The
  GGUF alone would suffice only via the v3 path (§4.4 follow-on).
- **B2 (blocks failure-control only): Qwen2.5-0.5B-Instruct BF16 safetensors
  directory** (HF `Qwen/Qwen2.5-0.5B-Instruct`). Same situation: GGUF only.
  Needed solely if §6.1 step 3 fails.
- **B3: target `.asmbin` artifacts** — absent by definition; created by
  step 2 once B1 (and if needed B2) clears. No action beyond the export run.

No other inputs are missing: engine binaries build from the worktree
(`make`), llama.cpp baseline tooling is the bench-MCP/llama-cli path already
in use on this host, and both target GGUFs for baseline logits are local.

---

## Patch-site summary (implementation checklist)

| # | File | Current lines | Change | Est. |
|---|---|---|---|---|
| 1 | `shared/constants.inc` | 180–181 | `CTX_QK_NORM 408` (uint32), `CTX_SIZE 408→416`; fix stale "256 bytes" comment `:121` | 2 lines |
| 2 | `shared/transformer.asm` | after 158 | loader `HDR_FLAG_QK_NORM` → `CTX_QK_NORM` store (§2) | ~5 lines |
| 3 | `shared/transformer.asm` | 451–492 | (optional) conditional min-payload norm term (§2.1) | ~3 lines |
| 4 | `shared/transformer.asm` | 822–839 | recipe branch: skip q/k slots, `post_norm` after in_norm (§3.1) | ~10 lines |
| 5 | `shared/transformer.asm` | 958 | §3c entry gate `je .knorm_done` (§3.2) | ~2 lines |
| 6 | `scripts/export_weights.py` | 235, 277–291, 327 | head-dim derive; tensor-probe conditional writes; conditional flag (§4.2) | ~20 lines |
| 7 | `scripts/verify_ref.py` | 63, 113–120, 239–241, 311–323 | `qk_norm` flag parse/forward gating + `--raw` (§5) — **lands first** | ~30 lines |

Out of scope (owned elsewhere): per-model EOS/specials (WS5, §4.3), v3 GGUF
exporter conditional (§4.4), untied lm_head, any kernel change, Qwen2.5 export
on the success path (§6.1 step 4).

## Risks / open questions

- **Line drift at implementation:** WS1 merge freezes v3 first; every anchor
  above must be re-grepped on the merged tree before editing (procedure:
  `grep -n "CTX_SIZE\|HDR_FLAG_QK_NORM\|q_norm\|knorm_done" shared/transformer.asm
  shared/constants.inc`). The *structure* (append-only ctx, single loader
  store after `.ver_done`, one recipe branch, one §3c gate, probe-based
  exporter) is line-number-independent.
- **Pass band for the logits gate** (§5.3/§6.1 step 3) is deliberately not
  invented here: derive it from the same-day Qwen3 flag=1 control run through
  the identical harness, then apply to SmolLM2.
- **B1 download** (SmolLM2 BF16 safetensors) needs coordinator approval +
  real-free-space check; it is the only hard blocker on the success path.
- If WS1's freeze changes the `CTX_*` tail (new fields appended after 400),
  §1.3's offset becomes "next free 8-byte slot at implementation time" —
  the append-and-bump rule and zero-shift property are what matter, not the
  literal 408.
