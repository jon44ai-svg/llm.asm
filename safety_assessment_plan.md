---
name: Safety assessment plan
overview: "One-shot, read-only safety and vulnerability assessment of llm.asm: three pure-assembly programs whose only real trust boundary is untrusted bytes (model files, checkpoints, CLI, and boot data), not the network."
todos:
  - id: trace-asmbin
    content: Trace .asmbin header fields from model_init through matmul, tokenizer, and KV arena sizing; confirm or retire H1-H3 with file:line
    status: pending
  - id: trace-os
    content: Review bare-metal paging, IDT, multiboot mmap, ACPI MADT, cmdline, and drivers as the ring-0 amplifier of the same parser
    status: pending
  - id: trace-train
    content: Review .gptckpt load order and phase-3 CLI dimensions for div-by-zero and wrapping imul before mmap
    status: pending
  - id: trace-build
    content: Review mkiso.sh, Makefile CMDLINE quoting, and export/verify scripts for injection and unpinned downloads
    status: pending
  - id: report
    content: "Write the findings report: confirmed issues, retired hypotheses, and Linux vs bare-metal impact. No patches, no exploit payloads"
    status: pending
isProject: false
---

# Safety and vulnerability assessment

One-shot review of this research repo. No patches in the same pass. Findings stay in the report: trigger, impact class, and file:line. No exploit payloads.

The binaries do not listen on the network and the models have no tools. A prompt cannot reach a shell unless a parser bug turns text into a memory error. The boundary that matters is **untrusted bytes in, native execution out**.

## Threat model

Attacker can supply:

- a `.asmbin` to [`build/asm-llm`](01-qwen3-inference/main.asm) (`-m`) or as the Multiboot module / ISO payload for [`build/asm-llm-os.elf`](02-baremetal-os/kernel.asm)
- a `.gptckpt`, corpus, or CLI dimensions to [`build/asm-gpt-train`](03-minigpt-train/main.asm)
- argv, stdin, kernel cmdline, PS/2, and COM1 text
- build inputs to [`scripts/mkiso.sh`](scripts/mkiso.sh) and [`Makefile`](Makefile) (`CMDLINE`, `MODEL`)

Out of scope: malicious hypervisor or firmware, red-teaming Qwen3 weights for harmful text, and third-party GRUB/QEMU/Hugging Face bugs. Happy-path weights from the README are assumed authentic; the loaders still have to reject a swapped file.

```mermaid
flowchart LR
  asmbin[".asmbin header and sections"] --> modelInit["model_init"]
  ckpt[".gptckpt dims"] --> gptInit["gpt_init_layout"]
  cli["argv stdin cmdline"] --> modelInit
  cli --> gptInit
  modelInit --> linuxElf["asm-llm process"]
  modelInit --> ring0["asm-llm-os CPL0"]
  gptInit --> trainElf["asm-gpt-train process"]
  boot["Multiboot mmap and ACPI MADT"] --> ring0
```

On Linux, a bad pointer is a crash in the user running the binary. On the OS, the same bug is ring 0: [`boot.asm`](02-baremetal-os/boot.asm) identity-maps `0..4 GiB` with PDE flags `0x83` (`P|RW|PS`) and sets `EFER.LME` only, so there is no NX. An out-of-range read can touch neighboring physical RAM instead of faulting.

## What already looks bounded

Record these as checked, not as open bugs, unless a later read contradicts them:

- File mmap is `PROT_READ`; arenas are `PROT_READ|PROT_WRITE`; link line has `-z noexecstack` ([`shared/syscalls.asm`](shared/syscalls.asm), [`Makefile`](Makefile)).
- Phase 1 thread count is clamped to `1..64` in [`tp_init`](shared/threads.asm). Worker stacks are private 64 KiB mappings.
- OS cmdline copy stops at `CMDLINE_BUF_SIZE - 1` (1024). Prompt value copy is capped the same way ([`kernel.asm`](02-baremetal-os/kernel.asm) around the `copy_cmd` loop).
- Chat lines are fixed buffers: 4096 bytes in phase 1, 1024 in the OS.
- Checkpoint load checks magic, version, `n_params`, and `file_size >= header + vocab + weight bytes` ([`main.asm`](03-minigpt-train/main.asm) `load_checkpoint`). The check happens **after** `gpt_init_layout` has already trusted the dimension fields.
- Verify scripts invoke children with argument lists, not a shell string.

## Hypotheses to confirm or retire

Each item is a lead from the pre-read, not a finding, until the pass cites the missing check and the first use of the value.

1. **Header is authority.** [`model_init`](shared/transformer.asm) checks `ASML` and version 1 or 2, then copies `dim`, `hidden`, `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`, `vocab`, `max_seq`, `layer_stride`, and section offsets. `HDR_FILE_SIZE` is defined in [`constants.inc`](shared/constants.inc) and never compared to the mmap length. Offsets are `base + off` with no range check. Arena size is a chain of `imul`/`shl` with no overflow test before `sys_mmap_anon`.
2. **Static quantize buffer.** [`quantize_x_q8_0`](shared/matmul.asm) writes `q8_xq` / `q8_xs`, sized by `Q8_MAX_K` (16384). The comment requires `K <= Q8_MAX_K`. `model_init` never enforces that. A header with `hidden_dim` or `q_dim` above 16384 is a BSS smash on the fast path. Qwen3-0.6B (`hidden=3072`) is inside the cap; a crafted file is not.
3. **Hash-table mask.** [`tok_encode_bpe`](shared/tokenizer.asm) probes with `(slot + 1) & ht_mask` from the header. A mask of 0 spins. A mask wider than the mapped table indexes off the file. On the OS that walk is a physical read.
4. **Ring-0 amplifier.** The bare-metal build compiles the same `model_init` with `-DBARE_METAL`. [`linker.ld`](02-baremetal-os/linker.ld) puts `.rodata` in the executable `PT_LOAD`. Page tables do not split kernel RX from RW. Review IDT, ACPI MADT walks in [`smp.asm`](02-baremetal-os/smp.asm), and the multiboot mmap walk in [`runtime.asm`](02-baremetal-os/runtime.asm) for unbounded loops and pointer trust. ACPI power-off ports in [`drivers.asm`](02-baremetal-os/drivers.asm) are a hardware-safety item if the README's "real machine" path is in scope: fixed QEMU ports are not a safe power-off on arbitrary chipsets.
5. **Checkpoint and CLI dimensions.** [`gpt_init_layout`](03-minigpt-train/model.asm) does `dim / heads` and a stack of `imul`s (`V*D`, `D*D`, `B*H*T*T`, `L * stride`) before any overflow or zero check. `heads == 0` is `#DE`. A wrapped `n_params` can make the later size check succeed while inner kernels use a different width. Phase 3 `--layers/--dim/--heads/--hidden/--batch/--seq` feed the same function from argv.
6. **Build injection.** [`mkiso.sh`](scripts/mkiso.sh) writes `${CMDLINE}` into `grub.cfg` through an unquoted heredoc. [`Makefile`](Makefile) `os-run` interpolates `'$(CMDLINE)'`. Confirm whether a quote or newline in `CMDLINE` becomes shell or GRUB commands. Local build only, unless CI passes untrusted cmdline.
7. **Supply chain.** README `curl` of TinyShakespeare and `hf download` are unpinned. Runtime ELFs do not open sockets. Note it; do not treat it as a code bug in the asm.
8. **Prompt and sampling.** Bounded buffers and no tool channel. Residual risk is a user treating raw Qwen3-0.6B or the Shakespeare sampler as a guarded assistant. State that in one paragraph and stop. No content-policy eval.

## Method

Work file-by-file along the data flow, not by grepping for "unsafe" names. Assembly has no libc sinks.

For every trust-boundary value record: source, width, check, first memory operand that uses it, and what happens on Linux versus under the identity map.

Priority order:

- [`shared/transformer.asm`](shared/transformer.asm) `model_init` and the forward pass uses of `layer_stride`, vocab, and KV geometry
- [`shared/matmul.asm`](shared/matmul.asm) `K` versus `Q8_MAX_K` and row-stride arithmetic (`K + (K >> 3)` / `K >> 4`), including `K` not a multiple of 32
- [`shared/tokenizer.asm`](shared/tokenizer.asm) offsets, hash mask, UTF-8, chat-template token writes versus `max_toks`
- [`shared/threads.asm`](shared/threads.asm) and [`03-minigpt-train/sgemm.asm`](03-minigpt-train/sgemm.asm): generation counter, futex wake, stack red zone, shared KV/activation races that can become memory errors rather than numeric drift
- [`02-baremetal-os/boot.asm`](02-baremetal-os/boot.asm), [`runtime.asm`](02-baremetal-os/runtime.asm), [`smp.asm`](02-baremetal-os/smp.asm), [`kernel.asm`](02-baremetal-os/kernel.asm), [`drivers.asm`](02-baremetal-os/drivers.asm): paging bits, IDT coverage (`#PF`, `#DE`, `#XM`, `#GP`), MADT length fields, line editor
- [`03-minigpt-train/model.asm`](03-minigpt-train/model.asm) and checkpoint load/save in [`main.asm`](03-minigpt-train/main.asm); corpus read size
- [`scripts/mkiso.sh`](scripts/mkiso.sh), [`Makefile`](Makefile), [`scripts/export_weights.py`](scripts/export_weights.py) for parser trust in the opposite direction (Python writing a file the asm will trust)

Numeric kernels (`exp`, `softmax`, `silu`) are in scope only where a hostile header or an unmasked FP exception becomes a fault the OS does not contain. Bit-exact PyTorch parity is not a security property.

## Report

Severity, only when the missing check is reachable from an input in the threat model:

- **Critical** — crafted file or boot module yields memory corruption at CPL0, or a write primitive in the Linux ELF beyond a clean crash
- **High** — crafted file yields memory corruption or unbounded allocation in the Linux ELF; reliable hang from a header field
- **Medium** — crash or DoS that stays in the calling process; build-script injection; missing clamp with a plausible CLI
- **Low** — hardening gap with no current reachability (non-PIE static ELF, executable `.rodata` in the ELF phdr while page tables ignore it anyway)
- **Info** — design notes: no sockets, no tools, prompt is not a privilege boundary

Each finding: location `file:line`, attacker-controlled field, missing check, first unsafe use, Linux impact, bare-metal impact if the code is shared, and the condition that makes it unreachable (for retired hypotheses).

No new markdown file unless you ask for one. The report is the review result. Fixes are a separate pass: reject headers whose offsets and sizes do not fit the mapping, cap `K` at `Q8_MAX_K`, reject `heads == 0` and overflowing dimension products before `mmap`, and quote or reject `CMDLINE` metacharacters.
