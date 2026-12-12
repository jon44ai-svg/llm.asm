# WS5 — Per-model specials / EOS in header: audit + design (PREP, staged)

Date: 2026-12-12. Status: **PREP only — implementation blocked on WS4**
(no-QK-norm branch; Wave 2 order WS1 → WS4 → WS5 per
`~/.commandcode/plans/cpu-inference-10-agent-worktrees.md` WS5).
Worktree: `/home/jon/.commandcode/worktrees/llm.asm/ws5-specials`
(branch `worktree-ws5-specials`, baseline `44d7526`). No engine code,
exporter code, benchmarks, or downloads in this deliverable.

Sources read in full: `shared/constants.inc`, `shared/tokenizer.asm`,
`shared/transformer.asm` loader (`model_init`, lines 118–360),
`01-qwen3-inference/main.asm` (prompt/decode/close paths),
`02-baremetal-os/kernel.asm` (same paths, bare-metal build),
`scripts/export_weights.py`, `scripts/export_gguf.py` (header writes),
`scripts/verify_ref.py`, `docs/cpu-inference/llmasm-extension-plan.md` §1 E/F/G
+ §3, `docs/cpu-inference/handoff-2026-12-12.md` WS5, the 10-worktree plan
WS5, and `docs/cpu-inference/progress/dashboard-format.md` (main tree copy;
this worktree baseline predates `progress/`).

## 0. Corrections to brief / plan premises (grep-proven)

Three premises in the dispatch brief and upstream plan do not match this
baseline. Each changes the design, so they are recorded first:

1. **`CTX_SIZE` is 408, not 392.** `shared/constants.inc:176-181`:
   `CTX_TOK_BYTES_END 384`, `CTX_WEIGHT_KIND 392`, `CTX_EMB_TAG 396`,
   `CTX_LAY_KINDS 400`, `CTX_SIZE 408`. 392 is the *offset* of
   `CTX_WEIGHT_KIND`. (The stale comment at `constants.inc:121` still says
   "256 bytes"; `g_ctx: resb CTX_SIZE` at `shared/transformer.asm:1470` is
   the only allocation and follows the define.) All §2 offsets are computed
   from the real 408.
2. **There is no `HDR_V3_TAGS` symbol at offset 120.** `grep -rn HDR_V3_TAGS`
   over `*.asm/*.inc/*.py` in this worktree returns nothing. The name exists
   only in prose (10-worktree plan kickoff + WS1 brief, written against the
   pre-baseline tree). In this baseline, offset 120 has no define and no
   reader; offset 112 is `HDR_OFF_LM_HEAD`, reused in v3 as the kind-table
   offset (§1). Design below therefore speaks of "bytes 120–127 (reserved)"
   and "extension bytes 128+", never of a tags-at-120 field.
3. **Extension-plan line numbers for E are stale by 12.** It cites
   `constants.inc lines 87–96`; the `TOK_*` block is lines 99–107 here.
   Its other citations (EOS `main.asm 636–639`, exporter 328–329) are exact.

## 1. Header byte map v1/v2/v3 (grep-proven) and placement recommendation

### 1.1 Bytes 0–111: identical in all versions

`shared/constants.inc:51-72` defines, and both exporters pack
(`scripts/export_weights.py:330-355`, `scripts/export_gguf.py:225-236`,
format `<4sIIIIIIIIIffIIIIQQQQQQ16s`, `calcsize == 128`):

| Bytes | Field | Notes |
|---|---|---|
| 0–3 | magic `ASML` | `HDR_MAGIC` |
| 4–7 | version 1/2/3 | `HDR_VERSION`; dispatch `transformer.asm:126-142` |
| 8–35 | dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size, max_seq_len (8×u32) | loader validates shapes `:178-251` |
| 40–43 | rms_eps (f32) | `HDR_RMS_EPS`; loader `:265-266` |
| 44–47 | rope_theta (f32) | `HDR_ROPE_THETA`; loader `:267-268` |
| 48–51 | **EOS_1 (u32)** | already per-file; loader → `CTX_EOS_1` `:261-262` |
| 52–55 | **EOS_2 (u32)** | loader → `CTX_EOS_2` `:263-264` |
| 56–59 | ht_mask (must == `HT_SLOT_MASK`, `:257-260`) | |
| 60–63 | flags (u32): 1 tied, 2 qk-norm, 4 fp16-scales, 8 kquant | `constants.inc:46-49` |
| 64–71 | off_tokenizer (u64) | only way sections are located |
| 72–79 | off_embed (u64) | |
| 80–87 | off_layers (u64) | |
| 88–95 | layer_stride (u64) | |
| 96–103 | off_final_norm (u64) | |
| 104–111 | file_size (u64) | validated `128 ≤ file_size ≤ mmap` (`:164-174`) |

Loader gate: mapping must be ≥128 B (`:119-120`); version must be 1, 2, or 3
else `.err_bad_hdr` (`:127-132`) — **version 4 is hard-rejected by today's
loader**, which constrains the placement choice (§1.3).

### 1.2 Bytes 112–127 by version: what is actually used

| Bytes | v1 (fp32 scales) | v2 (fp16 scales) | v3 (K-quant packed) |
|---|---|---|---|
| 112–119 | `HDR_OFF_LM_HEAD` u64 lm_head offset, **written 0, never read** (`constants.inc:73-74`; `export_weights.py:354` writes `b"\x00"*16`) | same | **kind-table offset (u64), read** `transformer.asm:287-297`; points at tail table `[embed tag][u16 layer words…]`, span-checked `1+2L` bytes |
| 120–127 | reserved, written 0 | reserved, written 0 | reserved, **must be zero** (`constants.inc:82`); written 0 (`export_gguf.py:232-239` patches only 112–119) |

Proof method: every `HDR_*` use in `shared/` was enumerated; the sole read
of `[r15 + HDR_OFF_LM_HEAD]` is `transformer.asm:287`, inside the
`CTX_WEIGHT_KIND != 0` (v3) branch (`:276-277` skips it for v1/v2). No code
reads or writes bytes 120–127 as fields in any version. Empirical check on
local artifacts (read-only): `qwen3-0.6b-q8_0.asmbin` (v2) 112–119 = 0,
120–127 = 0; `qwen3-1.7b-q8_0.asmbin` (v2) same; `qwen3-0.6b-q4k.asmbin`
(v3) 112–119 = 345477312 (kind-table offset = filesize−64), 120–127 = 0.

Tokenizer-section slack (relevant to rejected Option B, §1.4): the blob
header is 64 B (`TOK_HEADER_SIZE`, `export_weights.py:29`) holding four u64
offsets at 0/8/16/24 (`constants.inc:85-88`); bytes 32–63 are zero in every
blob and unread by the loader (`transformer.asm:352-381` reads only the
four offsets).

### 1.3 Recommendation: flag + 256-byte header extension, no version bump

**Primary design (for WS5 implementation, after WS4):**

- New flag bit `HDR_FLAG_SPECIALS = 16` (`constants.inc` flags block).
  Writers set it iff the extension below is present. No version change:
  v2 Q8_0 files and v3 K-quant files both gain the extension, distinguished
  from legacy files by the flag, not by version.
- Header grows 128 → 256 B **at write time only**: bytes 0–127 keep today's
  exact layout and per-version semantics (v3: 112–119 kind-table offset,
  120–127 still zero — do *not* mirror specials there), and bytes 128–255
  are a new extension block, written before the tokenizer section. All
  section offsets are header-relative fields, so shifting section starts by
  +128 needs no other format change; the loader never assumes a section
  starts at 128 (`transformer.asm:342` reads `[r15 + HDR_OFF_TOKENIZER]`).
- Extension layout (all u32):

  | Bytes | Field | Sentinel / rule |
  |---|---|---|
  | 128–131 | im_start | required when flag set; `< vocab_size` |
  | 132–135 | im_end | required; `< vocab_size`, ≠ im_start |
  | 136–139 | think_start (`<think>`) | `0xFFFFFFFF` = absent |
  | 140–143 | think_end (`</think>`) | `0xFFFFFFFF` = absent; both-or-neither |
  | 144–147 | nl (`\n` piece) | required; `< vocab_size` |
  | 148–151 | nl2 (`\n\n` piece) | `0xFFFFFFFF` = absent (see §2.1 fallback) |
  | 152–155 | specials_flags | 0 in this revision (reserved) |
  | 156–255 | reserved zero | future specials (bos/pad/tool) without another growth |

  EOS ids stay where they already are (bytes 48–55) — no duplication.
- Loader rule (`model_init`, beside the EOS load at `:261-264`): if
  `HDR_FLAGS & HDR_FLAG_SPECIALS`, require `file_size ≥ 256` (else
  `.err_bad_hdr` — flag-without-extension is corruption, not legacy), read
  and validate the six ids (`< CTX_VOCAB_SIZE`; think/nl2 both-or-sentinel
  checked), store to `CTX_*` (§2). If the flag is clear (every file written
  before WS5), store the Qwen3 constants of `constants.inc:99-107` instead.
  Either way the CTX fields are always populated, so consumers never branch
  on provenance. Optional hardening (recommend, not gate-blocking): also
  validate EOS_1/2 `< vocab` — true for all known files, catches corrupt
  headers early; today EOS is unchecked.

Why this placement satisfies "without breaking v3": v3 files load
byte-for-byte identically (flag clear → fallback); v3 semantics at 112–119
(kind offset) and 120–127 (zero) are untouched; a *pre-WS5 loader* reading a
*new* file succeeds at weight level because every field it reads is at its
old offset and it ignores unknown flag bits (it tests only bits 4 and 8,
`:135,146`) — for Qwen files its hardcoded chat ids happen to equal the
carried ones, so even chat stays correct; for SmolLM2 it degrades to
today's known-wrong chat (no crash, no regression). No version bump is
essential: version 4 would be hard-rejected by today's loader (`:131-132`).

### 1.4 Alternatives considered and rejected

| Option | Sketch | Verdict |
|---|---|---|
| A. Bytes 120–127 only | `{im_start, im_end}` u32 pair in the 8 free bytes; think/roles elsewhere | Fits only 2 of 6 needed ids; still needs a flag + fallback for think. Viable minimal variant if coordinator bans header growth, but splits the block. |
| B. Tokenizer-header slack | specials at `TOKH+32` (32 B free in the 64 B blob header, §1.2) | Fits all 6 ids, zero header change, both exporters share `build_tokenizer_blob`. Rejected as primary: specials split from EOS (two sources of truth, loader must thread tokenizer base into an early scalar load), and the brief/plan expectation is header-carried. Keep as fallback if WS1 freeze rejects 256 B headers. |
| C. Version 4 + extension | same extension, `HDR_VERSION=4` | Rejected: today's loader hard-rejects v4, so old-engine users lose even Qwen files written by new exporters. Flag-gating (primary) is strictly more compatible. |
| D. File-tail block after kind table | append specials after the v3 kind table | Rejected: tail slack after `pad64` is 0–63 B data-dependent (`export_gguf.py:218-221`); no guaranteed room. |

## 2. Hardcoded-id usage map and proposed CTX additions

### 2.1 Every hardcoded special id today (file:line)

Constants (`shared/constants.inc:99-107`): `TOK_ENDOFTEXT 151643`,
`TOK_IM_START 151644`, `TOK_IM_END 151645`, `TOK_THINK_START 151667`,
`TOK_THINK_END 151668`, `TOK_USER 872`, `TOK_ASSISTANT 77091`,
`TOK_NL 198`, `TOK_NL2 271`. (`TOK_ENDOFTEXT` has no asm consumer; EOS is
already header-driven, see below.)

| Site | Lines | Ids / mechanism | WS5 change |
|---|---|---|---|
| `shared/tokenizer.asm` `tok_build_chat_prompt` prefix | 182–184 | `TOK_IM_START`, `TOK_USER`, `TOK_NL` as immediates | im_start/nl from `g_ctx`; `user` BPE-derived (§2.2) |
| `shared/tokenizer.asm` suffix | 195–199 | `TOK_IM_END`, `TOK_NL`, `TOK_IM_START`, `TOK_ASSISTANT`, `TOK_NL` | im ids/nl from `g_ctx`; `assistant` BPE-derived |
| `shared/tokenizer.asm` think-off block | 205–208 | `TOK_THINK_START`, `TOK_NL2`, `TOK_THINK_END`, `TOK_NL2` (only when `think_mode==0`) | think ids/nl2 from `g_ctx`; skip whole block if think absent (sentinel) |
| `01-qwen3-inference/main.asm` decode stop | 636–639 | `cmp r14,[rbp+CTX_EOS_1/2]` — **already data-driven, no change** | none (becomes correct per-model purely via exporter) |
| `01-qwen3-inference/main.asm` KV-close | 698, 703 | `mov edi, TOK_IM_END` / `TOK_NL` fed to `transformer_forward` | `CTX_IM_END` / `CTX_NL` |
| `02-baremetal-os/kernel.asm` decode stop | 532–535 | same `CTX_EOS_1/2` pattern — no change | none |
| `02-baremetal-os/kernel.asm` KV-close | 591, 596 (+comment 585) | `TOK_IM_END`, `TOK_NL` | `CTX_IM_END` / `CTX_NL` |
| `shared/transformer.asm` loader | 261–264 | `HDR_EOS_1/2 → CTX_EOS_1/2` (no `<vocab` check) | add specials load (§1.3) beside it |
| `scripts/export_weights.py` | 328–329 | `eos_1=151645, eos_2=151643` hardcoded; header pack 330–355 writes `b"\x00"*16` tail | resolve per-model (§3); pack extension + flag |
| `scripts/export_gguf.py` | 224, 238–239 | `eos_1,eos_2=151645,151643`; patches kind offset into 112–119 | resolve from GGUF kv (§3); same pack |
| `scripts/verify_ref.py` | 178, 180, 291, 366 | chat ids `[151644,872,198]…[151645,198,151644,77091,198]`, think `[151667,271,151668,271]`; EOS from header fields (51–52) ✓ | parse flag+extension; build prompt from carried ids + BPE roles; version assert `(1,2)` at :37 already rejects v3 — extend with WS4 |
| `mcp-servers/hf-analysis/server.py` | 38–140 | `SPECIAL_TOKENS` list + `added_tokens_decoder` inversion — **reuse this logic** in exporters | none (pattern source) |

No other consumers exist: `grep` for every `TOK_*` define over all
`*.asm/*.inc` returns only the sites above (verified). `03-minigpt-train/`
defines none of them.

### 2.2 Principled split: carried vs BPE-derived ids

- **Carried as ids (cannot be BPE-derived):** im_start, im_end,
  think_start, think_end, nl, nl2. Added tokens are absent from the merge
  table, so `tok_encode_bpe("<|im_start|>")` yields ordinary pieces, never
  the special id — specials must travel as integers. NL/NL2 are carried
  (not derived in `main.asm`/`kernel.asm`) because the KV-close path needs
  nl as a scalar fed to `transformer_forward`; deriving it there would
  require a BPE call + buffer in both front-ends for no benefit.
- **BPE-derived at prompt-build time:** the role words `user` / `assistant`.
  `tok_build_chat_prompt` already calls `tok_encode_bpe` in the same file,
  so encoding the two literals through it into a small scratch buffer and
  splicing is self-contained and model-generic — it handles single-token
  pieces (Qwen: `user`=872, `assistant`=77091, proven §3.3) and multi-token
  pieces (SmolLM2: `user`=4093 single, but no `assistant` piece exists in
  its vocab at all — GGUF token list checked — so it BPE-encodes to
  several tokens; a carried u32 could not represent it anyway).
  Equivalence guard for the gate: on Qwen vocab, BPE-derived
  `[872]`, `[77091]`, `[198]`, `[271]` must equal today's immediates
  (empirically true today, §3.3; gate asserts it).
- Think-absent semantics (new): if think ids are the absent sentinel, the
  think-off empty block is omitted entirely in both think modes (the
  `--think` flag becomes a no-op for that model). This also fixes a latent
  bug: against Qwen2.5-0.5B, today's think-off suffix emits ids
  151667/151668, which in Qwen2.5's vocab are `[PAD151667]`/`[PAD151668]`
  (GGUF token list checked) — garbage prompt tokens. SmolLM2 has no think
  tokens at all.

### 2.3 Proposed CTX additions (baseline: `CTX_SIZE = 408`)

Append after `CTX_LAY_KINDS` (400, u64, ends at 408), u32-packed like the
existing tail fields `CTX_FP16_SCALES/SCALE_SHIFT` (`:174-175`):

| Field | Baseline offset | Type | Loaded from |
|---|---|---|---|
| `CTX_IM_START` | 408 | u32 | hdr 128 (or `TOK_IM_START` fallback) |
| `CTX_IM_END` | 412 | u32 | hdr 132 (or `TOK_IM_END`) |
| `CTX_THINK_START` | 416 | u32 | hdr 136 (or `TOK_THINK_START`; `0xFFFFFFFF` survives) |
| `CTX_THINK_END` | 420 | u32 | hdr 140 (or `TOK_THINK_END`) |
| `CTX_NL` | 424 | u32 | hdr 144 (or `TOK_NL`) |
| `CTX_NL2` | 428 | u32 | hdr 148 (or `TOK_NL2`; sentinel survives) |
| `CTX_SIZE` | 408 → **432** | | `resb CTX_SIZE` grows automatically |

**WS4 coordination (mandatory):** WS4 appends `CTX_QK_NORM` before
`CTX_SIZE` too (extension-plan §3.1). WS5 implementation must append after
whatever WS4 leaves as the tail — i.e. if WS4 takes 408 (size → 416), WS5's
fields start at 416 and size becomes 440. The rule is "append six u32 at
the then-current `CTX_SIZE`, bump by 24"; do not hardcode 408 in WS5 code
review. `_`EOS slots (`CTX_EOS_1/2` at 192/200) are untouched.

Buffer-bounds note for implementation: today's `tok_build_chat_prompt`
writes fixed slots trusting the caller-sized buffer (user text gets
`max_toks-16` headroom hint at `tokenizer.asm:190`). BPE-derived role
words make suffix length model-dependent (assistant piece count varies);
the WS5 edit must recount and bound-check against `max_toks` rather than
assume 5+4. Callers pass `CTX_BUF_PROMPT`-backed buffers; no caller change
expected beyond the KV-close immediates in §2.1.

## 3. Exporter: reading specials/EOS per model (sketch)

### 3.1 Resolution routine (new, shared by both exporters)

Add one resolver (in `export_weights.py`, imported by `export_gguf.py` as it
already imports `ew` at `export_gguf.py:43`; the GGUF variant takes the kv
dict instead of files). Priority order; first source that yields an id wins,
then **validate** (below):

1. **`tokenizer.json` `added_tokens`** (`{content → id}`): already parsed by
   `build_tokenizer_blob` (`export_weights.py:127,140-143`). Carries
   `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>` for
   Qwen3 (locally verified §3.3). This alone suffices for Qwen3/Qwen2.5
   safetensors dirs.
2. **`tokenizer_config.json`**: `eos_token`/`bos_token` strings +
   `added_tokens_decoder` (`{id: {content}}`) inverted — exactly
   `mcp-servers/hf-analysis/server.py:132-140`.
3. **`generation_config.json`**: `eos_token_id` (int or list) — authoritative
   generation-stop set (hf-analysis server `:147`).
4. **GGUF kv** (v3 path): `tokenizer.ggml.tokens` index lookup +
   `tokenizer.ggml.eos_token_id` / `bos_token_id` / `padding_token_id` /
   `unknown_token_id` (locally verified §3.3).

EOS assignment: `eos_1` = generation EOS[0] if present, else resolved
`<|im_end|>`, else resolved `eos_token`; `eos_2` = generation EOS[1] if
present, else resolved `<|endoftext|>`, else `eos_1` (duplicate is harmless:
stops compare both). NL/NL2 come from the tokenizer vocab pieces `Ċ`/`ĊĊ`
(GPT-2 byte-unicode for `\n`/`\n\n`; `build_tokenizer_blob` already builds
this map) — if `ĊĊ` is not a single vocab piece, store the absent sentinel
and let the tokenizer fall back to BPE-encoding `"\n\n"` literally in the
think-off path (known models both have the piece, so this is defensive).

Validation (fail loud, exporter-side): every present id `< vocab_size`;
im_start ≠ im_end; think both-present or both-absent; nl present. If no
source yields im_start/im_end at all, raise — do **not** silently keep
today's 151645/151643 defaults for a non-Qwen vocab. (A `--specials=qwen3`
legacy override may be added by the implementer for old workflows; default
must be fail-loud.) CLI surface: no new required args; optional
`--specials-from <dir>` defaulting to `--model-dir`.

Header pack change (both exporters): replace the 16 zero tail bytes with
`struct.pack("<Q", …)` logic generalized to: bytes 0–119 as today (incl.
v3 kind-offset patch), 120–127 zero, 128–155 extension block, 156–255
zero; set flag bit 16; `HEADER_SIZE = 256` for the reserved-bytes write at
`export_weights.py:250` (sections then follow via `pad64`, already
offset-driven). `build_tokenizer_blob` itself is unchanged under the
primary design (it already emits correct added-token bytes).

### 3.2 Expected values per target model

| Model | im_start | im_end | think | eos_1 / eos_2 | nl / nl2 | user / assistant (BPE) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B/1.7B | 151644 | 151645 | 151667 / 151668 | 151645 / 151643 | 198 / 271 | 872 / 77091 |
| Qwen2.5-0.5B-Instruct (WS4-failure control only) | 151644 | 151645 | absent | 151645 / 151643 | 198 / 271 | 872 / 77091 |
| SmolLM2-360M-Instruct | **1** | **2** | absent | **2 / 0** (`<\|endoftext\|>`=0) | 198 / 1116 | 4093 / multi-token BPE |

`eos_2=0` for SmolLM2 is the GGUF pad/unknown id; emitting token 0 stops
generation (it is the end-of-text family there) — acceptable and intended;
the gate (§5) checks the realistic trap instead: token 1 (im_start)
generated mid-stream must *not* stop decode.

### 3.3 Local-file availability (ls / read-only checks, 2026-12-12)

`models/` lives only in the main tree (gitignored); this worktree has none —
**no downloads were made and none are needed for prep**. What exists locally:

- `/home/jon/code/withcursor/llm.asm/models/qwen3-0.6b-bf16/` and
  `.../qwen3-1.7b-bf16/`: `config.json`, `model.safetensors`,
  `tokenizer.json` **only** — no `tokenizer_config.json`, no
  `generation_config.json`. Consequence: resolver source 1 (added_tokens in
  `tokenizer.json`) is load-bearing for today's Qwen exports; verified
  contents include 151643 `<|endoftext|>`, 151644 `<|im_start|>`,
  151645 `<|im_end|>`, 151667 `<think>`, 151668 `</think>`, vocab pieces
  `user`=872, `assistant`=77091, `Ċ`=198, `ĊĊ`=271; and via the current
  `verify_ref.AsmBinModel.encode_bpe`: `user\n→[872,198]`,
  `assistant\n→[77091,198]`, `\n\n→[271]` (BPE-derivation equivalence, §2.2).
- `models/gguf/` (10 files): `SmolLM2-360M-Instruct-Q4_K_M.gguf`,
  `qwen2.5-0.5b-instruct-q4_k_m.gguf`, `Qwen3-0.6B-Q4_K_M.gguf` (+ others).
  Read-only GGUF kv parse (`scripts/gguf_import.py` `GGUF.kv`, no writes):
  SmolLM2 tokens[0..2] = `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`
  (ids 0/1/2), `eos_token_id=2`, `bos_token_id=1`, `pad=unk=0`, `user`
  piece 4093, `ĊĊ` 1116, no `assistant` piece, no think tokens, 48,900
  merges; Qwen2.5: 151644/151645/151643, `eos=151645`, 151667/151668 =
  `[PAD151667]`/`[PAD151668]`, `user` 872, `assistant` 77091; Qwen3 GGUF:
  matches tokenizer.json incl. think 151667/151668.
- `docs/cpu-inference/data/hf-analysis-findings.jsonl` (main tree): dated
  `analyze_model` rows exist for Qwen2.5-0.5B-Instruct and Qwen3-0.6B
  (eos_token `<|im_end|>`, generation EOS `[151645,151643]`, specials as in
  §3.2) but **none for SmolLM2** — so SmolLM2's 1/2 values above rest on the
  local GGUF (authoritative for the GGUF-export path) and extension-plan
  §1 E/F; the safetensors-dir values must be re-confirmed at implementation
  time from that dir's `tokenizer.json` (expected present in the HF repo
  layout; absent locally today — flagged in §6, not downloaded per brief).

## 4. Compatibility matrix (loader × file)

Loaders: **old** = today's `model_init` (versions 1–3, ignores flag bit 16
and bytes ≥120); **new** = WS5 loader (§1.3 rule). "Chat ✓" means prompt ids
equal the model's own template; EOS stop is header-driven in both loaders.

| File | Old loader | New loader |
|---|---|---|
| v1/v2 legacy (Qwen3, no flag, 120–127 zero) | loads; chat ✓; EOS ✓ | loads; flag clear → constants fallback = same ids; chat ✓; EOS ✓ |
| v3 legacy (Qwen3 K-quant, no flag) | loads; chat ✓; EOS ✓ | loads; fallback as above; kind table via 112–119 unchanged ✓ |
| v2/v3 new (flag set, 256 B hdr, Qwen specials) | loads (offsets unchanged, unknown flag bit ignored); chat ✓ (constants == carried); EOS ✓ | loads; header specials win; chat ✓; EOS ✓ |
| v2/v3 new (flag set, SmolLM2 specials) | loads weights* ; chat ✗ (Qwen immediates incl. PAD think ids on think-off); EOS ✓ (2 from header fields) | loads; chat ✓ (incl. think-absent skip); EOS ✓ |

\* weight loading additionally requires WS4's no-QK-norm branch for
SmolLM2 in *both* loaders — orthogonal to WS5; the matrix isolates the
specials dimension. Hypothetical legacy SmolLM2 files do not exist (no
exporter could write correct EOS before WS5), so the new loader's fallback
path is only ever exercised by genuine Qwen files, where constants are
correct by construction.

Negative cases (new loader must reject with `.err_bad_hdr`): flag set but
`file_size < 256`; im_start/im_end ≥ vocab or equal; exactly one think id
present (non-sentinel). Exporter-side equivalents raise in Python (§3.1).

## 5. Gate: SmolLM2 chat vs Qwen3 regression (implementation phase)

Preconditions: WS4 merged (SmolLM2 `--raw` logits already proven — WS5 must
not be debugged against unproven weights); WS1 v3 semantics frozen (WS5
touches no v3 byte). All runs serial on an idle host (load < 0.2, one
benchmark at a time — handoff hard rule); no timing claims needed for WS5.

**Qwen3 regression (must not change):**
1. Existing artifact `models/qwen3-0.6b-q8_0.asmbin` (v2, flag clear) loads
   in the new engine; `tok_build_chat_prompt` output ids byte-identical to
   pre-WS5 for fixed prompts in both think modes (compare via
   `--print-toks` GEN/prompt dump or `verify_ref.py --compare-asm`):
   prefix `[151644,872,198]`, suffix `[151645,198,151644,77091,198]`,
   think-off adds `[151667,271,151668,271]`.
2. Freshly exported Qwen3 files (v2 via `export_weights.py`, v3 via
   `export_gguf.py` if that path is in scope for the merge): header bytes
   128–151 read back as §3.2 Qwen3 row via `verify_ref.py`; greedy decode
   prefix vs pre-change binary identical on the standard prompt; stops on
   151645.
3. `--raw` output unchanged (guards the BPE-derive refactor).

**SmolLM2 chat (new capability):**
4. Exported file parses back: im 1/2, eos 2/0, think sentinel, nl2 1116.
   Prompt-id assertion (via `verify_ref.py` mirror of the new
   `format_chat_prompt`): prefix `[1, 4093, 198]`, suffix
   `[2, 198, 1] + BPE("assistant") + [198]`, **no** think block in either
   think mode; ids exactly match HF `apply_chat_template` +
   `encode(add_special_tokens=False)` for the same message (the
   `verify_ref.py --compare-pt` tokenizer check, `:342-351`).
5. Engine chat smoke: model emits text, stops when it generates token 2;
   generating token 1 does not stop decode; second chat turn continues
   from KV-close (`<|im_end|>`+`\n` fed via `CTX_IM_END/CTX_NL`) with
   sensible continuity (smoke-level, not a quality score).
6. Qwen2.5 control (only if WS4 needed it): prompt ids carry think-absent
   skip — assert no 151667/151668 in prompt (today's engine emits those
   PAD ids; `verify_ref`-only check suffices, engine run optional).

**Negative tests:** crafted headers per §4 (truncated extension,
out-of-vocab im id, half-present think) rejected by loader and exporter.

## 6. Implementation checklist (Wave 2, after WS4) + open questions

Ordered, smallest-first; estimated ~60–90 lines across files, no kernel edits:

1. `shared/constants.inc`: `HDR_FLAG_SPECIALS 16`; `HDR_SPECIALS_*` offsets
   128–151; six `CTX_*` fields appended per §2.3 rule (after WS4 tail).
2. `shared/transformer.asm` `model_init`: specials load/validate/fallback
   beside EOS load (`:261-264`); update the stale "256 bytes" comment.
3. `shared/tokenizer.asm`: `tok_build_chat_prompt` reads `CTX_*`, BPE-derives
   role words with bounds checks, think-absent skip.
4. `01-qwen3-inference/main.asm:698,703`, `02-baremetal-os/kernel.asm:591,596`:
   immediates → `CTX_IM_END/CTX_NL`.
5. `scripts/export_weights.py`: resolver (§3.1 sources 1–3), header pack
   256 B + flag, fail-loud validation. `scripts/export_gguf.py`: GGUF
   resolver (source 4), same pack.
6. `scripts/verify_ref.py`: parse flag/extension (and accept v3), prompt
   builder from carried ids + BPE roles, keep EOS header path.
7. Run §5 gate serially; append outcome here + `requests-log.md`.

Open questions for the coordinator (smallest next step each):

- **256 B header vs WS1 freeze:** primary design grows the header at write
  time under a flag. If WS1's freeze is interpreted as "128 B forever",
  fall back to Option B (tokenizer-header slack, §1.4). *Next step: WS1
  owner confirms v3 freeze scope covers bytes ≥128 as additive space.*
- **SmolLM2 safetensors `tokenizer.json`:** not present locally (GGUF only).
  Implementation needs that dir (or must export SmolLM2 via the GGUF path).
  *Next step: WS4 decides SmolLM2 export source; WS5 follows it. No download
  in prep per brief.*
- **`export_gguf.py` in WS5 scope?** Brief names `export_weights.py`; the
  same hardcode lives at `export_gguf.py:224`. *Next step: confirm both
  exporters are WS5-owned (design above assumes yes).*
- **`docs/cpu-inference/data/` is gitignored** (`.gitignore:11 data/`) and
  untracked in this baseline, so this file will not appear in a plain
  `git status` diff — consistent with WS1's `data/native-q4k-report.md`
  deliverable path. *Next step: coordinator force-adds or copies on merge;
  `.gitignore` itself is WS10/coordinator territory, untouched here.*

## Appendix: evidence commands (re-runnable, read-only)

- Header/loader: `grep -n HDR_ shared/constants.inc shared/transformer.asm`;
  `grep -rn HDR_V3_TAGS` (empty); struct size via
  `struct.calcsize("<4sIIIIIIIIIffIIIIQQQQQQ16s") == 128`.
- Usage map: `grep -rnE 'TOK_|15164[0-9]|77091|CTX_EOS|HDR_EOS' --include='*.asm' --include='*.inc' --include='*.py' shared/ 01-qwen3-inference/ 02-baremetal-os/ scripts/`.
- Local artifacts: byte reads 112–127 of the three `.asmbin` files (§1.2);
  `tokenizer.json` added_tokens/vocab lookups + `AsmBinModel.encode_bpe`
  probes (§3.3); GGUF `kv` tokens/eos lookups for the three GGUFs (§3.3);
  `ls models/qwen3-0.6b-bf16/ models/gguf/` in the main tree.
- Dashboard schema: `docs/cpu-inference/progress/dashboard-format.md`
  (main tree) — row format for `progress/updates-ws5.jsonl` appended with
  this design.
