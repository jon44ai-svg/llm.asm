# Engine extension plan — native support for all wanted models (Wave 4)

Goal: llmasm runs every model family the user wanted (local GGUF inventory),
natively, at llama.cpp-comparable speed. Current engine supports: Qwen3 (dense,
q/k norm) + Llama-family without q/k norm (SmolLM2), quants Q8_0/Q4_K/Q5_K/Q2_K/
Q3_K, header v1/v2/v3, WS5 specials, no-K-norm branch (WS4).

## Unsupported and what blocks them

| Model | GGUF local | Blocker | Workstreams |
|-------|-----------|---------|-------------|
| LFM2-350M / LFM2.5-350M | yes (219M each) | arch lfm2: hybrid short-conv blocks + per-head output norms, gated attention | WS20 conv-block kernels, WS21 arch id + exporter |
| gemma-3-270m-it | yes (242M) | arch gemma3: sliding-window attention, dual norms, GeGLU, QK-norm-with-eps, final logit softcapping | WS22 SWA + norms, WS23 exporter |
| MiniCPM5-1B | yes (657M) | arch not implemented (dims/scale conventions differ) | WS24 investigation + arch |
| Qwen3.5-0.8B | yes (508M) | arch qwen3.5 (gated-delta/hybrid attention), exporter mapping | WS25 investigation + kernels |
| Qwen3-1.7B Q4_K_M GGUF direct | yes (1.1G) | mixed Q4_K/Q6_K layer tags; v3 loader requires homogeneous kinds | WS26 mixed-kind loader (per-tensor dispatch) |
| SmolLM2 Q4_K_M direct | yes (259M) | dim 960 not % 256 => v3 packed path blocked | WS27 general-K packed path or Q8_0 policy |

## Speed work (independent of arch support)

- Q4_K INT8 path: dual vpmaddubsw/vpmaddwd (q-term + correction term) instead
  of FP32 dequant+FMA. Comment at matmul.asm:813-822 rejected it for
  simplicity; expected ~2-3x on Q4_K decode (currently 10.3 vs Q8_0 32.15 tok/s).
- FAST_Q8 divergence bisect (SmolLM2 cos 0.9959 vs legacy 1.0): quantize-x-once
  vs head-major tp_gqa_attn.
- Q5_K/Q2_K/Q3_K kernels (WS2) end-to-end: embed-tag encoding decision, then
  a homogeneous GGUF to measure against.

## Order of attack

1. WS26 mixed-kind loader (unblocks the most-tested files first: 0.6B/1.7B Q4_K_M).
2. WS20-21 LFM2 (smallest hybrid; conv block is the only new kernel).
3. WS22-23 Gemma3 (SWA is a bounded change to attention; norms/GELU are small).
4. WS24 MiniCPM5 (investigate first; likely a dense llama-variant).
5. WS25 Qwen3.5 (largest unknown; spike first).
6. Speed: Q4_K INT8 kernel; FAST_Q8 bisect.
