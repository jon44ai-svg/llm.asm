#!/usr/bin/env python3
"""WS5 unit: tok_build_chat_prompt vs synthetic SmolLM2-style vocab."""
import struct, subprocess, sys
BIN = sys.argv[1] if len(sys.argv) > 1 else "/tmp/commandcode-1000/-home-jon-code-withcursor-llm-asm/5b1284a6-d748-4689-bc2c-b46990cf30e3/scratchpad/ws5/test_ws5"
ABSENT = 0xFFFFFFFF
def run(im_s, im_e, th_s, th_e, nl, nl2, think, prompt):
    inp = struct.pack("<6IB", im_s, im_e, th_s, th_e, nl, nl2, think) + prompt.encode()
    out = subprocess.run([BIN], input=inp, capture_output=True, check=True).stdout
    n, = struct.unpack_from("<I", out, 0)
    return list(struct.unpack_from(f"<{n}I", out, 4))
# SmolLM2-style: im 1/2, think absent, nl=1010 (base \n), nl2=6100, user->[4093], assistant->[5001,5002,5003]
exp_chat = [1,4093,1010,1072,1105,2,1010,1,5001,5002,5003,1010]
for think in (0,1):
    got = run(1,2,ABSENT,ABSENT,1010,6100,think,"Hi")
    print(f"smollm2 think={think}: {got} match={got==exp_chat}")
# Qwen-style with think present: im 151644/151645 (ids beyond vocab_sz field=49152? specials are ctx values, no check in prompt builder)
exp_q = [151644,4093,1010,1072,1105,151645,1010,151644,5001,5002,5003,1010,151667,6100,151668,6100]
got = run(151644,151645,151667,151668,1010,6100,0,"Hi"); print(f"qwen think-off: {got} match={got==exp_q}")
exp_qt = exp_q[:-4]
got = run(151644,151645,151667,151668,1010,6100,1,"Hi"); print(f"qwen think-on: match={got==exp_qt} {got}")
# nl2 absent fallback: BPE("\n\n")=[6100] (merged piece)
got = run(151644,151645,151667,151668,1010,ABSENT,0,"Hi"); print(f"nl2-absent fallback: match={got==exp_q} {got}")
assert got == exp_q, got
