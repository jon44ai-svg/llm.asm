# Vega 8 port of Qwen3-0.6B inference

Long-term project. This plan covers an inference port of Qwen3-0.6B onto the Vega 8 in this Ryzen 5 3450U. The bare-metal OS and the Mini-GPT trainer stay as they are.

The CPU program remains the reference. The GPU path is a second forward pass that must produce the same greedy tokens. The first real matrix-vector multiply decides whether the port is worth finishing: both processors share this laptop's DDR4, so a finished port can still be slower than `./build/asm-llm -t 4`.

## Where the GPU is reachable

The Vega 8 is a Picasso APU, `gfx909`, 8 compute units, wavefront size 64. Current ROCm and the WSL ROCDXG stack do not support that chip. Their GPU lists are RDNA discrete cards and newer Ryzen APUs.

From this WSL2 session the GPU shows up through `/dev/dxg`. The usable compute API is Vulkan, with Mesa's Dozen driver translating Vulkan compute to DirectX 12. On a native Linux boot the same shaders run on RADV. Kernels are written in Vulkan compute (GLSL or HLSL compiled to SPIR-V) so both hosts can run them. HIP and ROCm are not part of the plan.

Before any kernel work, a small probe must create a Vulkan device, print the device name, and dispatch one buffer add. If Dozen cannot see the Vega 8, the rest of the port waits until that probe passes.

## What moves, and what stays

The host keeps the `.asmbin` loader, the BPE tokenizer, the chat template, and sampling. Those are `model_init`, `tok_encode_bpe`, `tok_build_chat_prompt`, `argmax_f32`, and `sample_top_p`.

The GPU replaces the forward-pass math, one kernel per CPU function:

| CPU function | GPU kernel |
|---|---|
| `quantize_x_q8_0` | quantize the activation row, or skip it and compute in FP16 |
| `matmul_q8_0_range` | row-split matrix-vector multiply, the same split the thread pool uses |
| `rmsnorm_avx2` | RMSNorm |
| `rope_apply_avx2` | split-half RoPE |
| `gqa_attn_range` | QK-norm is separate; attention scores, softmax, and the value mix |
| `silu_mul_avx2`, `vec_add_avx2` | SwiGLU and the residual add |

The first matmul dequantizes the Q8_0 weights to FP16 and does FP16 fused multiply-adds. Vega has no int8 tensor cores, and a hand-written int8 dot can wait until the FP16 path already matches tokens. Weights stay in the existing `.asmbin` layout. The 614 MiB file is registered as host-visible memory so each token does not start with a copy. The KV cache is a device buffer. Decode stays one token at a time, matching the CPU program. Batching the prompt into a matrix-matrix multiply is a later change, because it is a different algorithm than the one in `transformer_forward`.

## Phases

1. **Device probe.** Vulkan loader, instance, physical device, compute queue, one shader, timings. Exit when the printed device is the Vega 8 and the add kernel matches the CPU.
2. **One matmul against the CPU.** Upload one Q8_0 weight block and one activation row. Compare the FP16 GPU result to `matmul_q8_0_range` with a loose absolute tolerance. Measure milliseconds against the same call on 4 CPU threads. Stop the port here if the GPU is slower, and record that number.
3. **The rest of one layer.** RMSNorm, the fused QKV projection, QK-norm, RoPE, GQA for one head group, SwiGLU, residual. Compare the layer output to the CPU forward pass at layer 0.
4. **Full model.** All 28 layers, final norm, tied embedding as the LM head, greedy argmax on the host. The acceptance test is the same prompt the README uses: the GPU token ids equal the CPU token ids for the whole generation.
5. **Chat.** Persistent KV cache across turns, `--chat` on the GPU path, and a tok/s line next to the CPU baseline.

Each phase is done only when its comparison passes. Phase 2 is the point where the project can be abandoned without a full forward pass.

## Skills required

Engineering skills, in the order the work needs them:

- **Vulkan compute.** Instances, queues, descriptor sets, storage buffers, push constants, pipeline barriers, and shader dispatch. Enough to submit one kernel and read the buffer back.
- **GCN/Vega execution.** Wavefronts of 64, local data share, coalesced 128-bit loads, and occupancy on 8 compute units. The matmul kernel maps rows to workgroups so each wave reads consecutive weight bytes.
- **WSL GPU plumbing.** `/dev/dxg`, the Windows Adrenalin driver, and Mesa Dozen. Knowing when a failure is the driver rather than the shader.
- **Qwen3 forward pass.** GQA with 16 query heads and 8 key-value heads, head size 128, QK-norm, split-half RoPE, SwiGLU, tied embeddings. This is already what `transformer_forward` does.
- **Quantized layout.** Q8_0 rows in the `.asmbin`: int8 values plus an FP16 scale every 32 elements. The GPU kernel has to read that layout without rearranging the file.
- **Numerical checking.** Compare GPU buffers to the CPU functions with a tolerance, then require exact greedy token ids on the full model.
- **Bandwidth accounting.** A token reads about 614 MiB. Shared DDR4 is the ceiling. Profiling is timestamp queries around the matmul, not a guess from shader complexity.

Agent skills to load while doing the work:

- The research skill, for the Vulkan and Vega sources behind the API and occupancy choices.
- Context7, for current Vulkan and shader-compiler syntax.
- The prototype skill, for the phase-1 device probe as a throwaway program.
- The test-driven-development skill, so each kernel is checked against the matching CPU function before the next kernel is written.
- The codebase-design skill, for the seam between the existing CPU forward pass and the GPU one.
- The diagnosing-bugs skill, once a kernel disagrees with the CPU or the device disappears under WSL.
- Ponytail, so the port stays a forward pass and a probe rather than a second framework.

The bare-metal, trainer, and Vercel skills are not part of this port.
