# Vega 8 Vulkan port of Qwen3-0.6B inference

**Status snapshot — 2026-11-27 (Phase 1 PASS-HARDWARE):** the Vulkan buffer-add probe **passes on the target Vega 8** via Windows-native Vulkan. WSL llvmpipe reports SKIP (exit 4) as expected; Windows enumerates `AMD Radeon(TM) Vega 8 Graphics` (`vendor 0x1002`, `device 0x15d8`, integrated, driver 21.30.44 / Vulkan 1.2.196, compute queue + timestamps), and the same source (via a staged copy to `%TEMP%\gpu-probe-win`, since `cmd.exe`/`vcvars64` cannot run from a UNC cwd) was built with the official LunarG Vulkan SDK 1.4.363.0 (`C:\VulkanSDK\1.4.363.0\Include`, `Lib\vulkan-1.lib`, `Bin\glslangValidator.exe`) + VS2022 MSVC 14.40 `cl.exe` (via `vcvars64.bat`) and run: output `device 0: AMD Radeon(TM) Vega 8 Graphics (type 1, api 1.2.196, vendor 0x1002, device 0x15d8)` / `selected: AMD Radeon(TM) Vega 8 Graphics` / `PASS: AMD Radeon(TM) Vega 8 Graphics computed a[i]+b[i] = 3*i for 256 elements`, exit 0. Windows interop is via `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe` (PowerShell 5.1.26100.9818); the WSL repo source is at `\\wsl.localhost\Ubuntu\home\jon\code\withcursor\llm.asm`. **Gate status: Phase 1 PASS-HARDWARE. Phase 2 redesigned matvec correctness PASS; formal performance gate INCONCLUSIVE/BLOCKED pending a same-host, comparable four-thread CPU/GPU cost measurement. Phase 3–5 remain blocked.**

**SDK privacy:** the planned Windows Vulkan SDK is the official LunarG SDK
(`winget install -e --id KhronosGroup.VulkanSDK`, 1.4.363.0 from `sdk.lunarg.com`).
Its privacy risks (data collection, cookies/session replay, AI/ML use, ad-partner
sharing, sale/share under CCPA, US transfer) are recorded in
[`04-gpu-probe/PRIVACY_RISKS.md`](04-gpu-probe/PRIVACY_RISKS.md) summarizing
https://vulkan.lunarg.com/content/privacy_policy.html.

This is a staged engineering roadmap, not evidence that any unpassed phase works. Update the status snapshot and decision log only when commands and results have actually been observed.

## 1. Charter, scope, and success definition

The goal is to run Qwen3-0.6B inference on the Vega 8 integrated GPU in the Ryzen 5 3450U while preserving the current CPU implementation as the behavioral reference. The intended accelerator is a Vulkan compute backend. The initial target is single-token decode, matching the existing forward pass rather than introducing a new inference algorithm. The first GPU matvec is a deliberate feasibility gate: a complete GPU port is not justified if that operation cannot compete with the four-thread CPU path under an honest end-to-end accounting of transfers and synchronization.

A successful result means that a documented, reproducible command runs the selected model through the GPU forward path; every intermediate operator comparison passes its declared numerical contract; greedy generated token IDs match the CPU reference for the acceptance prompt and generation length; chat retains a correct KV cache across turns; and performance is measured against the CPU baseline on the same machine. A buffer-add success alone proves only that a compute queue can execute a trivial shader. It does not prove that the Vega 8 is selected, that the model's quantized weights can be consumed, or that inference is correct or fast.

The CPU program remains the reference and fallback. The GPU path is an explicit opt-in execution route. The host continues to own model-file parsing, tokenizer behavior, chat prompt construction, sampling policy, CLI interaction, and user-visible output unless a later measured design decision changes that boundary. Vulkan dependencies and GPU build targets must not become prerequisites of the repository's default `all`, CPU `inference`, `check-all`, bare-metal OS, or trainer targets.

### In scope

- Qualifying a real Vulkan compute device on the target hardware.
- Establishing a narrow, testable GPU backend seam without perturbing CPU behavior.
- Reading the existing `.asmbin` Q8_0 model layout and comparing GPU results to existing CPU routines.
- Implementing the forward operations in gated increments, starting with a single matrix-vector multiply.
- Measuring correctness, memory use, and performance on the actual target device.
- Keeping reproducible commands and results for WSL, Windows-native access, or native Linux, depending on which route is verified.

### Out of scope

- Changing the CPU algorithm, replacing the current model format, or making an unrelated generic framework.
- Modifying the bare-metal OS or Mini-GPT trainer to depend on Vulkan.
- Adding prompt batching before single-token decode works and is measured.
- Porting native DeepSeek MLA/MoE or another model architecture as part of this project.
- Claiming a speedup before actual hardware measurements.
- Installing/upgrading Windows drivers, Vulkan SDKs, Mesa builds, or system packages without explicitly approved steps.

The port stops at a phase boundary if its acceptance conditions are not met. A blocked phase is an acceptable project result when it includes exact evidence, a concrete blocker, and a verifiable resume condition. Do not turn an environmental failure into an assumed pass or silently substitute software rendering for the target GPU.

## 2. Repository baseline and known constraints

The CPU inference code is primarily in `shared/transformer.asm`, `shared/matmul.asm`, `shared/math.asm`, and `shared/tokenizer.asm`, with model conversion in `scripts/export_weights.py` and CPU comparison support in `scripts/verify_ref.py`. `shared/constants.inc` defines the 128-byte `.asmbin` header offsets, runtime structure offsets, limits, and Qwen chat special-token IDs. The inference program is built by the root `Makefile` with NASM and `ld`. The separate `04-gpu-probe/` currently contains `probe.c`, `add.comp`, and a local Makefile; it uses GCC, the Vulkan loader, and `glslangValidator`.

The probe has been built with `-Wall -Wextra -Werror`, its GLSL has been compiled to SPIR-V, and the C program has been run. The observed WSL device is `llvmpipe (LLVM 20.1.2, 256 bits)`. The program correctly reports that this is a software device and exits with a skip status rather than treating it as the target. `vulkaninfo --summary` likewise reports llvmpipe. Setting `VK_ICD_FILENAMES` to the installed `radeon_icd.json` makes enumeration fail with `Failed to detect any valid GPUs in the current config`; `/dev/dri` is absent. `/dev/dxg` and WSL D3D12 libraries are present, but no Dozen Vulkan ICD was found. The existence of a Gallium `d3d12_dri.so` file does not mean a Vulkan Dozen ICD is registered.

The bare `powershell.exe` name is not on this shell's `PATH`, but Windows interop works by invoking `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe` directly. PowerShell reports version 5.1.26100.9818, and `Test-Path` confirms the repo source is visible through `\\wsl.localhost\Ubuntu\home\jon\code\withcursor\llm.asm`. Windows `vulkaninfo.exe --summary` exits 0 and reports AMD Radeon(TM) Vega 8 Graphics (`vendorID 0x1002`, `deviceID 0x15d8`), integrated GPU, AMD proprietary driver 21.30.44, Vulkan 1.2.196. Full `vulkaninfo` reports a compute-capable queue with `timestampComputeAndGraphics = true` and 64 valid timestamp bits. This is device-enumeration evidence, not yet a buffer-add dispatch pass. `cl.exe` is not on `PATH`, but Visual Studio 2022's C++ x64 workload and Windows SDK components are installed. No Vulkan SDK path, Vulkan SDK headers, or `glslangValidator.exe` were found in the checked locations or `PATH`; the WSL headers and GLSL compiler are accessible from the repo share, but Windows compilation/linking still needs a verified tool invocation.

The model header carries dimensions, but the loader is not a generic transformer runtime. `model_init` validates upper bounds including `Q8_MAX_K`, requires compatible multiples, validates the GQA ratio, and requires the tokenizer hash-table mask expected by the implementation. `transformer_forward` computes a fixed per-layer tensor layout and uses Qwen3-specific semantics. The loader's acceptance of dimensions does not imply arbitrary architecture support. These limitations matter to this Qwen3 port only insofar as they constrain the exact tensor shapes and strides the GPU code must support.

The environment has already installed Vulkan development headers, `vulkan-tools`, `glslang-tools`, and `spirv-tools`; `mesa-vulkan-drivers` was already present. The GPU apt installer records only packages newly installed by that script in `scripts/.gpu-apt-installed.txt`; its paired uninstaller uses that manifest. Do not conflate these build dependencies with the missing Dozen ICD. Do not run an install or uninstall script without reviewing its effect and package manifest.

The plan's working assumptions are deliberately provisional:

| Assumption | Evidence so far | Required check |
|---|---|---|
| The target is a Picasso/Vega 8 APU (`gfx909`) with eight CUs and wavefront width 64 | Repository notes and hardware target description | Confirm exact adapter name/PCI identifiers and driver-reported capabilities through a working backend |
| Vulkan compute is the shared shader API | Existing plan and probe use Vulkan | Verify an actual target adapter exposes a compute queue and required storage-buffer operations |
| Windows-native Vulkan reaches the APU | Vega 8 (`1002:15d8`) enumerated; buffer-add dispatch passed; redesigned matvec correctness passed on representative fixtures | Preserve Windows-native Vulkan as the hardware validation route; use WSL llvmpipe only for compile/SKIP checks |
| WSL + Dozen may reach the APU through `/dev/dxg` | `/dev/dxg` exists, but no Vulkan Dozen ICD was found | Install/build/enablement must be separately investigated and explicitly approved; enumerate the physical GPU |
| Native Linux + RADV is possible | Shader API is portable; current WSL has no `/dev/dri` | Test only on a native Linux boot with an installed supported driver |
| Host-visible model weights avoid repeated per-token copies | Proposed in the original plan, not proven | Query memory properties, validate mapping/import semantics, and measure; retain a staged-copy fallback |

## 3. Architecture and host/device boundary

The implementation must keep one source of truth for model interpretation and user-visible inference. A small GPU backend is preferable to splitting tokenizer, CLI, and chat behavior into a second program. At a design level, the host should own lifecycle and policy; the device should own the arithmetic buffers and kernels. The first implementation can be a standalone validation harness in `04-gpu-probe/`, but before connecting it to inference, record the chosen interface and ownership boundaries.

### Host responsibilities

The host loads and validates `.asmbin`, applies the model metadata and bounds checks, exposes tensor offsets/strides, tokenizes input, builds the chat template, chooses greedy or sampled output, and emits text. It creates the Vulkan instance/device/queue and owns resource creation, dispatch ordering, barriers, synchronization, errors, and destruction. It also determines when a GPU call is allowed and when to report a clear backend error rather than silently falling back. CPU execution remains available as an explicit mode and numerical oracle.

### Device responsibilities

The device computes the forward-pass tensor operations selected by the implementation. It receives activations, weights (or a supported mapped/imported view), positions, dimensions, and per-dispatch parameters through descriptor sets and push constants or equivalent fixed buffers. It writes outputs to GPU-visible buffers. The initial backend should avoid having shaders reinterpret the full model header or tokenizer structures; host-side validation should translate validated model metadata into simple, explicit kernel arguments.

### Proposed logical backend seam

The eventual seam should be small enough to test as a unit and should not expose Vulkan details to tokenizer/chat code. At minimum it needs operations equivalent to:

- initialize a backend for a validated model and selected device;
- report backend/device capabilities and memory strategy;
- run one forward step for token ID and position, optionally requesting logits;
- reset or retain KV-cache state according to the existing conversation lifecycle;
- release resources and report errors with enough information to distinguish unsupported device, allocation failure, shader/pipeline failure, synchronization failure, and numerical mismatch.

This is a design target, not a commitment to a specific C ABI. Agent E proposes the exact interface after model-layout and device constraints are known. Do not add speculative abstractions to the assembly CPU path merely to mirror a GPU API. The integrator should require explicit ownership of Vulkan handles and buffers, documented thread-safety, and a clean test seam.

### Data movement and dispatch

Decode is sequential: token `t` depends on KV state through `t-1`. A dispatch pipeline may group operations where doing so removes overhead without changing math, but all required dependencies must be visible through explicit Vulkan barriers. Begin with clear dispatches and correctness checks; fuse kernels only after profiling shows the launch or memory overhead warrants it. Model weights are read-only. Activations and KV entries are read/write. The plan assumes neither device-local nor host-visible allocations are guaranteed; backend setup must select memory types from reported flags and verify the chosen behavior.

A mapped source file is not automatically a Vulkan storage buffer. Its address, alignment, allocation type, importability, device address, and synchronization requirements must be checked against the selected backend. The fallback design is an explicit staging/upload path that preserves the source file layout, perhaps copying the whole weight region once at initialization. Weights must not be copied on every token unless an intentional benchmark identifies that as the only workable route and the cost is included in performance results.

## 4. Model data contract and tensor layout

The `.asmbin` file is the interface between the exporter and current inference code. The GPU must consume the exact exported representation or a deliberately versioned and tested variant. Phase 2 should begin with a selected weight block and activation row, not a new exporter. Any format change is a separate reviewed decision because it affects the CPU loader, bare-metal reader, tests, and model artifacts.

The 128-byte header uses fixed offsets defined in `shared/constants.inc`: magic/version, dimensions, head counts, vocabulary, sequence capacity, RMS epsilon, RoPE theta, EOS tokens, tokenizer-table mask, flags, file offsets, layer stride, final norm offset, and file size. Validate all referenced spans before giving device offsets to shaders. Require checked multiplication/addition for rows, layer sizes, cache sizes, offsets, and buffer ranges. The header's file-size and section-offset fields are not a substitute for validating each tensor's full byte range.

The current model's dense projections are Q8_0 matrices. The row encoding is quantized signed-byte values with a scale for each 32-element block; exported v2 uses FP16 scales and the older representation uses FP32 scales. The CPU code selects row stride based on the scale width. GPU loads must match the version and block order exactly. In particular, a shader may not assume a contiguous `K`-byte row: its row includes scale bytes. The Phase 2 fixture must include a nontrivial row spanning multiple quantization blocks and use a known activation vector so a wrong scale offset cannot accidentally pass.

The forward pass derives tensor pointers from one fixed layer stride and a fixed order of normalization weights and projection matrices. In `shared/transformer.asm`, this layer layout includes four norm vectors and the Q, K, V, O, gate, up, and down projections; Q, K, and V are packed contiguously for the fused CPU matmul call with documented row counts and strides. The GPU integration must preserve the alignment and row-stride rules rather than infer a different tensor ordering from names alone.

The GPU allocation plan should account separately for:

1. the model's read-only weight bytes;
2. temporary activation vectors, projection outputs, logits, and attention scratch;
3. the persistent KV cache for the configured maximum sequence length;
4. shader/descriptor/pipeline resources and any staging buffers;
5. system memory pressure from the CPU mapping and shared APU memory.

KV cache sizing is proportional to layers × sequence length × KV width × element size in the current CPU layout. Confirm whether the GPU cache will use the same scalar representation and order. Avoid reducing context silently to make allocation pass; if a maximum is reduced, surface it in CLI output and test coverage. Use 64-bit host arithmetic and verify actual buffer-size limits before allocating. Report model residency and the cost of initialization separately from per-token latency.

The selected design should first keep `.asmbin` unchanged. If Vulkan cannot consume the source mapping directly, use a one-time upload buffer and preserve all tensor offsets. A transformed or repacked format can be considered only after a measured need, with a versioned exporter test, CPU compatibility plan, and verification that the transformed bytes decode to equivalent CPU tensors. No per-layer format should be inferred solely from Qwen conventions.

## 5. Numerical contract and reproducibility

Numerical agreement has two levels. Operator-level validation compares each GPU output with its existing CPU function, localizing issues while tolerances are still diagnosable. End-to-end greedy decoding requires exact token-ID equality for the full tested generation. Passing the intermediate tolerance does not waive the token criterion; passing token equality for one prompt does not mean every possible sampling path is identical.

Use the CPU functions as references where available: `matmul_q8_0_range` for the quantized matrix-vector product; `rmsnorm_avx2` for RMSNorm; `rope_apply_avx2` for split-half RoPE; `gqa_attn_range` for grouped attention; and the existing projection, activation, residual, final norm, and logits sequence inside `transformer_forward`. The exporter and `scripts/verify_ref.py` provide model/reference context. The fixture table should state, for every stage, input source, shape, output source, maximum absolute error, relative error or norm criterion, non-finite checks, and acceptance threshold with a short rationale. Thresholds should be chosen from observed CPU/GPU arithmetic behavior, not tuned after seeing a failing output merely to make it pass.

GPU FMA, FP16 scale conversion, reduction ordering, and transcendental implementations can differ from AVX2/FP32 CPU arithmetic. Start by accumulating partial sums in FP32 even if weights or products use FP16. Record the conversion point and precision for each kernel. Test values that include positive and negative accumulations, zero and subnormal values where supported, maximum quantized values, and cases near a greedy-logit tie. Flush or reject NaN/Inf according to a clearly defined policy; do not let a non-finite activation produce a seemingly valid token through undefined comparisons.

For exact-token tests, pin the model artifact, prompt text, chat template, max generation length, tokenizer version, decoding mode, and all sampling settings. Greedy mode needs no RNG; any sampling test must record seed and RNG state. Save token IDs separately from rendered text so whitespace/template differences are distinguishable from model drift. Compare CPU and GPU logits before argmax at the final stage when a token differs. Preserve the first divergence position and top candidate logits in diagnostics.

Reproduction reports must identify source revision, model filename/size/hash when available, device name/vendor/device ID, driver and Vulkan API version, shader compiler version, build command, test command, exit code, and relevant output. Distinguish expected skip from failure and from pass. Never publish a benchmark without stating whether upload, synchronization, or initialization is included.

## 6. Backend/device qualification and Phase 1

Phase 1 qualifies the execution environment before any model kernel is attempted. A valid pass requires all of the following on the target Vega 8: the Vulkan loader enumerates a physical device whose identity is confirmed as the APU; a compute-capable queue family is selected; storage buffers can be allocated and bound; a compute pipeline is created; a dispatch executes; results are synchronized and read back; every expected buffer-add output matches the CPU; and the backend reports enough device/memory/timestamp information to make Phase 2 measurable. A CPU software implementation can be useful for debugging but is not a hardware pass.

### Candidate paths and decision order

1. **WSL2 Vulkan path:** `/dev/dxg` and Windows D3D12 libraries are present, but no Vulkan Dozen ICD is registered and `/dev/dri` is absent. WSL Vulkan currently selects llvmpipe, which correctly exits SKIP (4). Dozen installation/build remains an unverified alternative and requires separate approval; do not assume the Gallium D3D12 driver file is a Vulkan ICD.
2. **Windows-native Vulkan path using staged WSL repo sources:** verified and preferred hardware route. The source of truth remains `\\wsl.localhost\Ubuntu\home\jon\code\withcursor\llm.asm`; copy the probe sources and fixtures to `%TEMP%\\gpu-probe-win` because `cmd.exe` cannot use the UNC directory as its working directory. Invoke PowerShell by its full WSL path `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe`. Windows-native Vulkan enumerates the Vega 8 and the buffer-add probe passed there. VS2022 and LunarG Vulkan SDK 1.4.363.0 have been used to build and run both buffer-add and redesigned matvec probes. The redesigned correctness evidence is recorded in the Phase 2 retry below; it does not by itself decide performance.
3. **Native Linux path:** on a native Linux boot, test RADV and the same SPIR-V probe, recording exact distribution/driver/device. This is a candidate because the shader is Vulkan, not because this route has been tested.
4. **Software ICD:** llvmpipe remains available for pipeline/API development and regression checks, but its result must be labeled software-only and cannot unblock hardware-dependent Phase 2.

On Windows, use a cautious diagnostic sequence. From WSL, invoke the verified full executable path `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command '...'`; the bare `powershell.exe` command is not on this shell's `PATH`. This PowerShell version and UNC access have already passed. Windows `Get-CimInstance Win32_VideoController` identifies AMD Radeon(TM) Vega 8 Graphics (`PCI\VEN_1002&DEV_15D8&SUBSYS_86FD103C&REV_C2`), and `C:\Windows\System32\vulkaninfo.exe --summary` identifies the integrated GPU as Vulkan device `1002:15d8`, driver 21.30.44 / Vulkan 1.2.196. Full `vulkaninfo` reports compute queues and valid timestamps. Those checks are read-only and have passed, but adapter enumeration is not a Vulkan compute dispatch pass. The next step is to compile and run the buffer-add shader on that Windows Vulkan device. Visual Studio 2022's C++ workload and Windows SDK are installed; no `cl.exe` was found on `PATH`, no Vulkan SDK was found in checked locations, and `glslangValidator.exe` was not found. Resolve the compiler environment (for example via VS developer environment), headers/import library, and shader compilation path before invoking a build. Avoid modifying driver or SDK installations in this phase.

The existing probe should be built with `make -C 04-gpu-probe`, its shader with `make -C 04-gpu-probe prog.spv`, and executed with `./04-gpu-probe/probe --spv 04-gpu-probe/prog.spv`; `make -C 04-gpu-probe check` combines build and execution. In a native Windows build, the plan must define the Windows compiler/tool invocation after Workstream A confirms tools and UNC compatibility; do not paste an unverified MSVC command into this document as if tested. When execution is through the UNC share, source remains in the repo. Generated output may be written to a controlled build directory if the Windows toolchain cannot write into the share.

Record Phase 1 as one of:

- **PASS-HARDWARE:** Vega 8 identity confirmed, buffer-add passes, memory/queue details recorded.
- **PASS-SOFTWARE-ONLY:** probe and shader work on llvmpipe, clearly not a target-hardware pass; useful only for development.
- **FAIL-SHADER/API:** a qualified target is visible but allocation, pipeline, dispatch, synchronization, or values fail. Include validation output and minimal reproduction.
- **BLOCKED-ENVIRONMENT:** no target Vulkan device or required tool/interop is accessible. Name the exact missing condition and resume command.

Do not start Phase 2's hardware benchmark until PASS-HARDWARE. Shader/compiler work that does not require target speed may continue in a clearly separated experimental branch, but it cannot be presented as evidence of GPU feasibility.

## 7. Phase 2 — one Q8_0 matvec and go/no-go

Phase 2 is the economic decision point. It asks whether a useful representative projection can be calculated correctly and at a rate that justifies building more of the port. It is not a promise that the GPU will win: the Vega 8 shares system DDR4 bandwidth with the CPU, the operation is memory-heavy, and dispatch/synchronization overhead may outweigh compute for a single activation row.

### Correctness design

Start with one representative weight matrix and one activation vector exported or constructed from deterministic data. Test at least the model's actual Q/K/V or MLP projection dimensions and one smaller shape to expose launch overhead. Use original Q8_0 row encoding and FP16 scales. The shader should derive each block scale and its 32 quantized values using the same order and signedness as the CPU. Accumulate in FP32 initially and write an output vector in the documented format. Include boundary checks for row count, `K` divisible by block size, buffer byte ranges, and dimensions within device limits.

The CPU reference is `matmul_q8_0_range` with matching weights, input, row range, and quantization mode. Compare every output, not just a checksum. Report max absolute error, RMS error, relative error where meaningful, and any non-finite values. Capture output vectors on failure. The comparison should test both FP32-scale and FP16-scale model encodings if both are still supported by the intended model artifacts; otherwise explicitly narrow the supported input version.

### Performance protocol

Use the same actual hardware and stable power/thermal conditions for CPU and GPU. Warm both paths, pre-touch CPU memory, repeat enough runs to report median and a dispersion measure, and state clocks/power mode only if observed. Measure GPU execution with Vulkan timestamp queries when supported and valid for the queue; otherwise use a synchronized wall-clock measurement and label it as such. Separate pipeline creation, buffer allocation, weight upload, dispatch, queue completion, and readback. Report both kernel-only time and per-token realistic cost including required host/device synchronization and activation movement. For a full resident weight model, report initialization separately and amortized decode cost; never compare CPU compute-only time to GPU upload-inclusive time without also showing comparable regimes.

Compute effective bytes read and estimated bandwidth from the actual matrix encoding, plus an explicitly qualified estimate of total model bytes read per token. Avoid deriving a confident throughput claim from nominal DDR4 bandwidth alone. Repeat measurements and include the raw sample count and values (or attach a machine-readable record) so outliers are visible. Run CPU with the documented four-thread baseline, `./build/asm-llm -t 4`, using the same selected operation and thread-pool conditions as faithfully as possible. If the CPU executable cannot expose an isolated matvec, add a test harness only after integration review; do not use a different algorithm without documenting it.

### Go/no-go policy

The threshold is predeclared: realistic GPU cost greater than 2× the four-thread CPU cost on any representative shape is NO-GO; a ratio from 1× to 2× requires an explicit owner decision; a ratio at or below 1× meets the numeric threshold but still requires explicit authorization for Phase 3. Correctness is a separate mandatory gate. If evidence is not comparable, record the performance result as inconclusive/blocked rather than choosing a favorable interpretation. Future kernel fusion, reducing copies, or prompt batching cannot be used to erase an observed result; each requires separate justification and measurement.

**Workstreams B/C locked (2026-11-27).** CPU reference: `matmul_q8_0_range`
(`shared/matmul.asm`, `FAST_Q8=1` default INT8×INT8 and `FAST_Q8=0` FP32-activation
variant; Python oracle `scripts/verify_ref.py:matvec_q8_f32`). Q8_0 encoding
(`shared/matmul.asm:4-12`, `scripts/export_weights.py:quantize_matrix_q8_0_row_split`):
row = `[K int8][K/32 scales]`; v2 FP16 scales `row_stride = K + (K>>4)` bytes,
v1 FP32 scales `row_stride = K + (K>>3)`; block size 32; CPU semantics =
`sum_b(scale_w[b]*scale_x[b] * dot(q[32b..32b+31], xq[32b..32b+31]))` with FP32
accumulation (FAST_Q8=1 quantizes `x` to Q8_0 too — GPU target per plan §7 is
FP32 activation accumulation). The model artifact is present in `models/`; the
Phase 2 evidence below uses deterministic fixtures and does not claim to have
benchmarked the actual model weights. Representative shapes (Qwen3-0.6B projection
shapes, reproduced with deterministic fixtures):
q/o (`q_dim×dim`), k/v (`kv_dim×dim`), gate/up (`hidden_dim×dim`),
down (`dim×hidden_dim`), plus one small shape for launch overhead. Thresholds
(predeclared): correctness — max abs err ≤ `1e-3 * max(|out|)` (FP32-accum
GPU vs FP32-accum CPU, same encoded weights; INT8×INT8 CPU path allowed
`1e-2` relative), cosine ≥ `0.999`, zero non-finite; invariance — every output
compared, not just checksum; run both v1 (FP32) and v2 (FP16) scale encodings.
Performance threshold (predeclared, before measurement): **NO-GO if GPU per-token
realistic cost is > 2× the CPU 4-thread (`./build/asm-llm -t 4`) cost** for any
representative projection with upload/sync included. A result between 1× and 2×
requires an explicit owner decision; it is not automatic GO. A result ≤1× meets the
numeric performance criterion but still requires explicit authorization before
Phase 3. Rationale: shared DDR4 bandwidth + dispatch overhead make a GPU win
uncertain; 2× is a learning/portability tolerance, not a speedup claim.

Phase 2 report includes GPU identity, matrix shape/format, exact CPU and GPU commands, correctness metrics, warm-up/repetition method, timing samples, upload/dispatch/readback split, effective bandwidth estimate, go/no-go threshold, decision, and known confounders.

### Original kernel result (2026-11-27): correctness PASS, diagnostic performance poor

This is the historical result for the original one-row-per-invocation shader, not the redesigned kernel and not the formal four-thread gate. Device: AMD Radeon(TM) Vega 8 Graphics `1002:15d8`, Vulkan 1.2.196, Windows-native (LunarG 1.4.363.0, VS2022 cl). The probe compared resident GPU dispatch+fence time with its internal single-thread scalar CPU loop. The GPU timing excluded initial upload. The original performance result motivated the redesigned retry; it did not directly measure the declared four-thread CPU criterion.

Original correctness (all PASS, cos = 1.0000000):

| Shape / format | max_abs | tolerance |
|---|---:|---:|
| 16x1024 v2 FP16 scales | 6.7e-6 | 0.037 |
| 16x1024 v1 FP32 scales | 9.5e-6 | 0.037 |
| q_proj 2048x1024 | 1.1e-5 | 0.071 |
| gate_proj 3072x1024 | 1.1e-5 | 0.060 |
| down_proj 1024x3072 | 2.7e-5 | 0.099 |
| o_proj 1024x2048 | 1.9e-5 | 0.097 |

Original performance (median of 20 dispatch+fence samples, resident weights):

| Shape | GPU ms | CPU 1-thread scalar ms | ratio | effective GPU BW |
|---|---:|---:|---:|---:|
| 16x1024 (launch overhead) | 0.298 | 0.020 | 14.5x | 0.06 GB/s |
| q_proj 2048x1024 | 3.201 | 2.915 | 1.10x | 0.70 GB/s |
| gate_proj 3072x1024 | 3.697 | 3.795 | 0.97x | 0.90 GB/s |
| down_proj 1024x3072 | 12.870 | 3.926 | 3.28x | 0.26 GB/s |
| o_proj 1024x2048 | 4.569 | 3.035 | 1.51x | 0.49 GB/s |

### Redesigned kernel retry (2026-11-27): correctness PASS, performance gate INCONCLUSIVE

The redesigned shader (`matvec.comp`: 4 rows/workgroup, shared activation block, cooperative lane reduction) was compiled with glslangValidator 11.15 and run on the Windows-native Vega 8 using LunarG Vulkan SDK 1.4.363.0 and VS2022. The repository sources were staged to `%TEMP%\\gpu-probe-win`; `cmd.exe` cannot use the WSL UNC path as its working directory. The checked-in `matvec-build.bat` now calls `matvec-shapes-redesign.bat`.

Commands: from Windows PowerShell, set the working directory to `%TEMP%\\gpu-probe-win`, then run `matvec-build.bat`. This verified run used `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command` to copy the current probe sources and fixtures from `\\wsl.localhost\\Ubuntu\\home\\jon\\code\\withcursor\\llm.asm\\04-gpu-probe`, enter the staging directory, and invoke `cmd.exe /c matvec-build.bat`. Device selected: AMD Radeon(TM) Vega 8 Graphics (`1002:15d8`), Vulkan 1.2.196. WSL probe still reports llvmpipe `SKIP` (exit 4).

Correctness: all checks passed, no non-finite output, cosine 1.0000000:

| Shape / format | max_abs | tolerance |
|---|---:|---:|
| 16x1024 v2 FP16 | 7.63e-6 | 0.0371 |
| 16x1024 v1 FP32 | 7.63e-6 | 0.0371 |
| q_proj 2048x1024 v2 | 1.14e-5 | 0.0707 |
| gate_proj 3072x1024 v2 | 1.14e-5 | 0.0597 |
| down_proj 1024x3072 v2 | 3.05e-5 | 0.0987 |
| o_proj 1024x2048 v2 | 1.91e-5 | 0.0966 |

Redesigned GPU timing below is median of 20 dispatch+fence samples with weights resident; comparison column remains the probe’s single-thread scalar CPU loop and is diagnostic only:

| Shape | GPU median ms | CPU 1-thread scalar median ms | diagnostic ratio |
|---|---:|---:|---:|
| q_proj 2048x1024 | 1.789 | 4.689 | 0.382x |
| gate_proj 3072x1024 | 2.475 | 7.554 | 0.328x |
| down_proj 1024x3072 | 2.859 | 5.654 | 0.506x |
| o_proj 1024x2048 | 1.641 | 4.820 | 0.340x |

Additional measurements: `cpubench.c`, built with `FAST_Q8=1`, ran the actual four-thread `tp_matmul_q8_0` assembly wrapper under WSL. It validated all outputs against a CPU reference that models the CPU’s Q8-quantized activations. Representative 30-run medians were q_proj 0.0740 ms, gate_proj 0.1098 ms, down_proj 0.1346 ms, and o_proj 0.1282 ms. These samples had scheduling outliers, and the CPU ran under WSL while the GPU ran under native Windows; the GPU uses FP32 activations while the default CPU path quantizes activations. Therefore these values are not an apples-to-apples formal gate, although the observed CPU medians are far below the GPU’s resident dispatch medians.

A separate Windows full-process GPU wall-clock run (20 repetitions each; includes process startup, Vulkan setup, fixture loading/upload, dispatch/synchronization, and readback) measured medians q_proj 157.016 ms, gate_proj 225.632 ms, down_proj 256.631 ms, and o_proj 170.461 ms. The matching full raw samples were observed in the session output; they were not persisted as a durable file. No matching same-host CPU process-level measurement was taken. Do not divide those measurements by the WSL CPU wrapper numbers and call that a formal ratio.

**Decision: correctness PASS; formal performance gate INCONCLUSIVE/BLOCKED.** The redesigned kernel is substantially faster than the original shader on representative shapes and passes the hardware correctness fixtures. The CPU harness and Windows GPU probe were not run in a matching environment; Windows has MSVC and NASM is not currently available in the staged harness to assemble the reference routines, while WSL Vulkan sees only llvmpipe. CPU activation quantization also differs from the GPU FP32-activation path. The current evidence strongly suggests the GPU is not competitive for single-token matvec, but missing comparability prevents a formal GO/NO-GO determination under the declared rule. Phase 3–5 remain blocked. Resume when either (a) NASM and compatible build/link support are available on Windows to run the four-thread AVX2 harness beside the Vega 8 probe with documented comparable timing, or (b) a supported single OS environment can access both the Vega 8 Vulkan device and the four-thread CPU harness. Retain all timing-scope and activation-arithmetic caveats; do not infer a pass from scalar-CPU comparisons.

## 8. Phase 3 — one-layer forward equivalence

Only start after a hardware-qualified Phase 1 pass, Phase 2 correctness pass, and explicit performance go decision. The objective is to implement one layer's math and show that all relevant intermediate values for layer 0 agree with CPU within the declared tolerances. Do not jump directly from one matvec to a full-model token test; too many interacting operators would make failures difficult to localize.

The layer's ordered dataflow in `transformer_forward` is the contract: embedding dequantization creates the initial activation; RoPE tables are computed for the token position; input RMSNorm creates the projection input; the fused Q/K/V projections produce query, key, and value vectors; QK-Norm is applied per head; split-half RoPE transforms Q and K; K and V are stored in the layer's KV cache; grouped-query attention computes scores, softmax, and value mixing; O projection and residual update the activation; post-attention normalization feeds gate/up projection, SiLU-mul, and down projection; final residual produces the layer output. The implementation should confirm exact order, offsets, and scratch semantics against the assembly before coding each operator.

Build a dataflow table giving producer, consumer, shape, element type, buffer owner, CPU counterpart, and validation point for every intermediate. Check projection tensor orientation: CPU matvec's row layout and output indexing may differ from a naive shader's workgroup mapping. Check GQA head mapping against the CPU's `n_heads / n_kv_heads` grouping. Check RoPE split-half indexing and cosine/sine tables at positions 0, 1, and a nontrivial position. Check softmax's maximum subtraction, masking/sequence length, and attention scale. Ensure KV cache writes for current position do not read uninitialized future positions.

Implement and validate sequentially in dependency order, but retain enough instrumentation to compare each intermediate. RMSNorm and RoPE should be tested on isolated vectors before use in a full layer. Attention should be tested with deterministic Q/K/V and multiple sequence lengths. Residual and SwiGLU tests should have standalone fixtures. The integrated layer-0 run should compare after each stage and report the first mismatching operator and index. If error grows layer by layer later, layer 0 remains the fixed baseline for debugging.

Do not optimize away intermediate buffers before correctness is established. Once the unoptimized layer passes, use profiling to identify dispatch-bound operators and memory traffic. Kernel fusion may be added in isolated changes, retaining equivalence tests before and after. Vega's wavefront width, local data share, vectorized/coalesced memory loads, and occupancy are optimization questions to measure, not assumed answers. A GPU-specific optimization must not change CPU routines or their result contracts.

Phase 3 accepts only if the layer output is within its declared tolerance, all stage fixtures pass, no non-finite data is produced, cache write/read semantics are validated, repeated runs produce stable comparisons, and CPU/OS/trainer checks still pass. Record shader sources, SPIR-V compiler flags, device, queue family, dispatch dimensions, barriers, timestamp samples, and any optimization toggles.

## 9. Phase 4 and 5 — full-model decode and chat

### Full-model decode

After one-layer equivalence, connect the GPU backend to the existing host loader and forward-pass lifecycle. Begin with a fixed token sequence and compare GPU and CPU layer-by-layer for a small number of layers, then all model layers. This incremental comparison distinguishes a local kernel issue from a cache/stride/resource issue. Verify model weight offsets and per-layer pointers against the `.asmbin` header. Exercise positions 0 and 1 first, then a short context, then the acceptance prompt. Confirm final norm, tied embedding lookup for the LM head, logits ordering, and host greedy argmax ownership.

The acceptance test is the same prompt and generation settings documented in the README at the time this phase begins. Record the prompt and settings verbatim in the test procedure to avoid later ambiguity if README changes. Compare token IDs across the full generated continuation; rendered text is secondary. A mismatch report contains first differing token index, CPU/GPU token IDs, top logits on both paths, and layer/operator diagnostics. Do not suppress close-logit differences or alter CPU tie behavior to force an apparent match.

Test resource limits with the actual configured context length and a shorter override. Verify allocations fail cleanly with a useful diagnostic. Measure model initialization, first-token latency, steady-state decode tok/s, memory usage where observable, GPU queue time, and total wall-clock time. State whether the host is contending with CPU execution and whether model data is resident or staged. Run the CPU baseline under identical model, prompt, generation length, and machine conditions.

### Persistent chat

Only after full-model single-turn generation passes, carry the GPU KV cache across multiple user turns. Validate turn-boundary prompt construction against the CPU path, EOS handling, position advancement, cache retention and reset rules, and resource lifetime when a conversation ends. Compare CPU and GPU token IDs turn by turn. Include a test where the conversation is reset and ensure stale KV entries do not leak into the next session. The host continues to own the chat template and user interaction unless a narrowly scoped reviewed interface requires otherwise.

Expose GPU execution only through an explicit option or binary/target selected by the user; preserve CPU as default. Report selected backend and device early so software rendering cannot masquerade as acceleration. Include a performance line next to CPU baseline only when both measurements use comparable prompts, output length, warm-up, and inclusion of synchronization. Document behavior if the GPU is unavailable: either clear failure or explicitly requested fallback, never silent substitution.

Phase 4 accepts only exact greedy token equality on the documented test, validated model bounds, stable resource lifecycle, and passing repository regressions. Phase 5 accepts only multi-turn equality, correct persistent/reset cache semantics, clear backend selection, and reproducible tok/s reporting. Any mismatch returns to the earliest failing validation layer rather than loosening final criteria.

## 10. Parallel subagent work packages and ownership

Parallel subagents should reduce independent discovery work, not create concurrent edits to shared assembly and build files. One integrator owns `plan.md`, approves interfaces, assigns files, merges results, and is accountable for the final correctness story. Each workstream should return a concise evidence-backed report before receiving implementation ownership. If agents edit code later, file ownership must be explicit and non-overlapping; `shared/transformer.asm`, root `Makefile`, `.asmbin` definitions, and the GPU backend seam each have a single owner at a time.

### A — Vulkan host/device qualification

Investigate WSL2 + Dozen, Windows-native Vulkan via `powershell.exe`, and native Linux + RADV. Own only environment reports and reproducible device-enumeration instructions; do not edit inference or probe implementation. Inputs are the current probe, package state, `/dev/dxg`, Windows adapter visibility, driver/runtime information, ICD inventory, and the WSL UNC source path. Return exact commands, executable availability, device name/vendor/device identifiers, driver/API versions, queue capabilities, buffer-add result, exit codes, and unresolved blockers. Only a verified physical Vega 8 passes. llvmpipe remains software-only. Windows route reports must distinguish Windows device visibility from WSL process access.

### B — CPU reference and numerical fixtures

Map every proposed GPU operator to a CPU reference function and design deterministic fixtures, tolerances, and mismatch diagnostics. Own the validation matrix and fixture-generation recommendations, not Vulkan kernels. Inputs include `shared/transformer.asm`, `shared/matmul.asm`, `shared/math.asm`, `scripts/verify_ref.py`, and exported model layout. Return shape, reference function, input origin, comparison metric, proposed threshold rationale, non-finite checks, and failure-localization method. Preserve exact greedy token IDs as final acceptance; intermediate tolerances must never be used to explain away a token mismatch.

### C — Weight format and device-memory feasibility

Trace the `.asmbin` header, quantized row encoding, scale versions, alignment, fixed layer tensor order, and runtime bounds. Calculate model, activation, scratch, and KV-cache sizes with checked arithmetic; compare host-visible/mapped memory with explicit one-time staging as hypotheses. Own a layout/memory report, no loader rewrite. Validate the arithmetic against an actual exported artifact but do not allocate model-scale buffers during exploration. List required Vulkan capabilities as runtime checks. If actual model files are absent, state the missing artifact and provide reproducible calculation inputs rather than inventing sizes.

### D — Matvec design and performance methodology

After A passes hardware and B/C establish contracts, propose the minimal FP16-dequantizing Q8_0 matvec and fair benchmark. Own design and benchmark protocol before coding. State matrix shapes, workgroup mapping, output ownership, scale conversion, accumulation type, buffer strategy, validation metrics, timestamp support, warm-up and repeated sample policy, bytes read, and go/no-go threshold. Do not benchmark llvmpipe as target performance. A later kernel implementation receives a dedicated shader/test file list and cannot begin until Phase 1 and numerical fixtures pass.

### E — Backend seam and integration

After A-C return constraints, propose and then own the host/backend interface, Vulkan resource lifecycle, error reporting, explicit opt-in build/run integration, and integration order. Inputs are reports A-D and current CLI/Makefile behavior. Deliver a data ownership diagram, public/internal API boundary, build dependency graph, files touched, and regression plan. Preserve the CPU default and ensure Vulkan never leaks into bare-metal/trainer dependencies. No cross-cutting source edits begin before integrator review.

### F — Layer operator decomposition

After B establishes validation and D records a Phase 2 go decision, map the layer-0 forward pass into an ordered operator graph. Own the dependency diagram and intermediate-output tap specification first. Detail RMSNorm, fused QKV, QK-norm, split-half RoPE, KV cache, GQA score/softmax/value mix, O projection, residuals, gate/up, SiLU-mul, down projection. Later code should be divided by non-overlapping shader files where feasible; no parallel edits to the orchestration seam. Return CPU counterpart, tensor shape, read/write dependencies, synchronization, and acceptance test for each stage.

### G — Reproducibility, runbook, and risk tracking

Document exactly how to reproduce builds, test outputs, backend identity, benchmark records, and blocked conditions across Linux/WSL/Windows. Own runbook and status/decision artifacts but no kernel or loader code. Include `powershell.exe` command lines where Windows-side checks are needed, the UNC source path, expected outputs, and how to proceed if interop is not available. Every claim must be tagged attempted, passed, failed, or blocked and tied to captured evidence.

### Parallel orchestration and handoffs

A, C, and G can investigate independently. B can investigate CPU references in parallel with A/C. D consumes A, B, and C before finalizing any kernel contract or performance threshold. E designs the backend seam after A-C constraints are known. F waits for B and a Phase 2 go decision. Full-model decode and chat are serial integration milestones after one-layer equivalence. The integrator should not ask two agents to edit the same shared file at once.

Every agent handoff states: task/question; exact repository revision and files inspected; files changed (normally none for research tasks); commands and complete relevant outputs; conclusions with confidence; assumptions; unresolved questions; recommended next owner; and whether its gate passed. Permission denial, missing tool, or unavailable hardware is a concrete blocked result, not a reason to invent an alternative result. The project's task ledger may track pending/in-progress/completed/stuck work; it is not a substitute for evidence, and a task is marked stuck only with a specific blocker and resume condition.

## 11. Integration, test matrix, and benchmark records

GPU targets remain separate and opt-in. The `04-gpu-probe/Makefile` currently offers `all`, `prog.spv`, `check`, and `clean`. If root build integration is later added, use a distinct target such as `gpu-probe` or `gpu-check` that is not a dependency of `all`, `inference`, `check-all`, `os`, or `train`. Keep GPU-specific package prerequisites documented separately. A clean CPU-only environment must continue to build and test without Vulkan headers, loader, shader compiler, Windows interop, or a GPU.

The integration matrix should include:

| Area | Required variants | Acceptance |
|---|---|---|
| Probe | Target hardware; software ICD when useful | Physical Vega 8 result is separately identified; buffer-add matches |
| Matvec | Representative Q/K/V and MLP dimensions; relevant scale encoding | Every output compared to CPU and within predeclared tolerance |
| Layer | Position zero, one, and later short context; GQA grouping | Intermediate outputs meet contract and no invalid cache reads occur |
| Full model | CPU vs GPU on documented prompt and generation length | Exact greedy token IDs |
| Chat | Two or more turns, then reset | Exact token IDs and correct KV persistence/reset |
| CPU regressions | Existing inference, math tests, reference script | No behavior/build regression |
| Protected targets | Bare-metal OS and trainer build/check | No Vulkan link/dependency or unexpected output changes |
| Failure paths | No Vulkan device, unsupported memory, allocation/pipeline error | Clear failure, no silent false GPU report |

Each benchmark record should be machine-readable or a Markdown table with fields for date, source revision, model hash/name, test shape, scale format, device identity, driver/API, compiler, command, raw timing samples, median/dispersion, warm-up count, upload/allocation inclusion, dispatch/synchronization/readback inclusion, CPU thread count, effective bytes, estimated bandwidth, correctness error metrics, power/thermal context if observed, and decision. Store durable records inside the repository in an agreed location; large binary captures or model weights stay out of version control unless deliberately reviewed. Do not create log files in system temporary directories for durable evidence.

Run existing CPU and protected-project tests before and after GPU integration. If an optional dependency is missing, the GPU target should produce an actionable diagnostic while CPU targets remain usable. Build scripts must not auto-install system software, fetch a driver, or change Windows state. A backend cannot label itself “Vega 8” based only on vendor ID; record device name and identifiers and confirm the mapping against host diagnostics.

## 12. Risks, decision log, and phase handoff checklist

### Primary risks

- **Backend availability:** the current WSL stack lacks a visible Dozen Vulkan ICD and RADV has no `/dev/dri`; it selects llvmpipe and correctly reports SKIP. Windows-native Vulkan has passed buffer-add and redesigned matvec correctness on the Vega 8. The remaining blocker is comparable same-host CPU/GPU performance evidence, not device access.
- **False hardware confidence:** llvmpipe is Vulkan-capable but CPU-backed. The probe explicitly identifies software devices and must keep that behavior.
- **Shared-memory bandwidth:** the Vega 8 and CPU share system memory, making nominal GPU compute capability a poor predictor of single-token decode speed. Measure full costs and stop at Phase 2 if the predeclared threshold is missed.
- **Memory mapping assumptions:** Vulkan buffers are not automatically aliases of the `.asmbin` mapping. Test actual memory properties and retain one-time staging as a fallback.
- **Numerical drift:** quantized scale decoding, accumulation order, RoPE indexing, softmax reduction, and FP16 rounding can affect greedy choices. Compare stage by stage and keep exact token equality at model level.
- **Fixed format/layout:** current CPU loader's dimensions, Q8 bounds, tokenizer table mask, flags, and fixed per-layer tensor order restrict the port. Do not treat a header-driven dimension as generic architecture support.
- **Scope creep:** backend integration, prompt batching, exporter redesign, multi-model support, and CPU refactors can obscure the first feasibility result. Defer each unless the gated evidence requires it.
- **Tooling variability:** Vulkan SDK/compiler/PowerShell availability differs by host. Capture versions and exact commands; do not turn machine setup into an unreviewed install script.

### Decision log

Use dated entries with decision, evidence, alternatives considered, owner, and revisit condition. Initial decisions:

1. Vulkan compute is the planned shader API; ROCm/HIP are not the target path for this Vega 8 port.
2. CPU inference remains the reference and fallback; tokenizer/chat/sampling remain host-owned initially.
3. The initial matvec dequantizes Q8_0 weights and uses FP16-capable arithmetic with FP32 accumulation unless testing justifies a change.
4. Prompt batching is deferred until single-token decode is correct and the matvec go/no-go has passed.
5. Windows-native Vulkan is the verified Phase 1 route: PowerShell 5.1.26100.9818 via `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe`; LunarG SDK 1.4.363.0; VS2022 `vcvars64`+`cl.exe`; source staged to `%TEMP%\gpu-probe-win` (UNC cwd unsupported by cmd); buffer-add **PASS on Vega 8 `1002:15d8`** (exit 0, 256 elements). Revisit only if the Windows route regresses.
6. WSL Dozen and native Linux RADV remain unverified alternatives. The WSL source tree stays canonical; stage its probe sources to `%TEMP%\\gpu-probe-win` for Windows-native builds because `cmd.exe` rejects a UNC working directory. The current Phase 2 resume condition is a same-host, comparable four-thread CPU/GPU benchmark with activation arithmetic and timing boundaries documented; Phase 3 remains locked until that gate and explicit authorization.

### Run-order checklist

- [x] Confirm status snapshot and exact current hardware/interop environment.
- [x] Complete Workstreams A-C and capture evidence; make no performance claim yet.
- [x] Get an actual Vega 8 Vulkan compute PASS for Phase 1.
- [x] Lock numerical fixtures and tensor layout before matvec implementation.
- [x] Validate redesigned representative Q8_0 matvec correctness on Vega 8. **Result: PASS across listed shapes/formats (see retry record).**
- [ ] Complete comparable same-host four-thread CPU/GPU performance gate. **Blocked/inconclusive; do not claim GO or NO-GO from mixed WSL/Windows timing.**
- [ ] ~~If GO and explicitly authorized, implement one layer~~ — blocked by unresolved Phase 2 performance gate.
- [ ] ~~Validate full-model greedy token equality before chat work~~ — blocked by Phase 2 gate.
- [ ] ~~Validate multi-turn KV behavior~~ — blocked by Phase 2 gate.
- [x] Run CPU, bare-metal, and trainer regression checks and verify GPU dependencies remain opt-in. No files outside `04-gpu-probe/` (plus this plan) were modified; CPU/bare-metal/trainer sources untouched, GPU work fully opt-in.
- [x] Publish the observed Phase 2 retry result with commands and artifacts. **Correctness PASS; formal performance decision remains INCONCLUSIVE/BLOCKED pending a comparable same-host baseline.**

Each phase handoff must include the evidence required by its successor. If a gate blocks, preserve completed work, identify the smallest missing prerequisite, and stop downstream implementation. This keeps the project useful even if the target driver is unavailable or the shared-memory matvec is not competitive.
