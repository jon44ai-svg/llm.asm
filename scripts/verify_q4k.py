#!/usr/bin/env python3
"""
End-to-end verification harness for native Q4_K (v3 packed) support.

Steps (serial, load-gated):
  1. Clean build: make clean && make inference FAST_Q8=1 (+ test-math)
  2. Kernel unit check: scripts/test_q4k.py (asm dequant vs gguf_import oracle)
  3. Q8_0 regression: scripts/test_math.py against build/test_math
  4. Greedy same-prompt runs: Q8_0 control (.asmbin v2) vs Q4_K artifact
  5. Decode tok/s at -t 4, medians of 3, serially, idle-host gated (load<0.2)

Artifacts:
  control : models/qwen3-0.6b-q8_0.asmbin   (existing v2)
  q4k     : models/qwen3-0.6b-q4k.asmbin    (v3; build first with
            scripts/export_gguf.py from a homogeneous GGUF -- see
            docs/cpu-inference/data/native-q4k-report.md)

Usage: python3 scripts/verify_q4k.py [--q4k models/qwen3-0.6b-q4k.asmbin]
       [--skip-build] [--prompt "..."] [--n 48]
"""

import argparse
import os
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, **kw):
    print(f"$ {' '.join(cmd)}", flush=True)
    kw.setdefault("text", True)
    kw.setdefault("errors", "replace")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, **kw)
    if r.stdout:
        print(r.stdout.rstrip())
    if r.stderr:
        print(r.stderr.rstrip())
    return r


def load1():
    return float(open("/proc/loadavg").read().split()[0])


def wait_idle(threshold=0.2, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        l = load1()
        if l < threshold:
            return l
        time.sleep(2)
    return load1()


def parse_decode_tps(stderr_txt):
    m = re.search(r"decode\s*:.*?([\d.]+) tok/s", stderr_txt)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4k", default="models/qwen3-0.6b-q4k.asmbin")
    ap.add_argument("--control", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--prompt", default="Explain in one sentence how a CPU cache works.")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    print("=== [1/5] clean build ===")
    if not args.skip_build:
        r = run(["make", "clean"])
        assert r.returncode == 0
        r = run(["make", "inference", "test-math", "FAST_Q8=1"])
        assert r.returncode == 0, "build failed"
    for b in ("build/asm-llm", "build/test_math"):
        assert os.path.exists(os.path.join(ROOT, b)), b
    r = subprocess.run(["ls", "-lh", "build/asm-llm", "build/test_math"],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.rstrip())

    print("\n=== [2/5] kernel unit check (test_q4k) ===")
    # build the q4k test binary (not a Makefile target yet)
    r = run(["nasm", "-f", "elf64", "-DFAST_Q8=1", "-Ishared/",
             "01-qwen3-inference/test_q4k.asm", "-o", "build/test_q4k.o"])
    assert r.returncode == 0
    r = run(["ld", "--gc-sections", "-s", "-z", "noexecstack", "-z", "noseparate-code",
             "build/syscalls.o", "build/math.o", "build/matmul.o",
             "build/test_q4k.o", "-o", "build/test_math_q4k"])
    assert r.returncode == 0
    r = run([sys.executable, "scripts/test_q4k.py", "build/test_math_q4k"])
    assert r.returncode == 0, "kernel unit check FAILED"

    print("\n=== [3/5] Q8_0 regression (test_math.py) ===")
    r = run([sys.executable, "scripts/test_math.py", "build/test_math"])
    assert r.returncode == 0, "Q8_0 regression FAILED"

    print("\n=== [4/5] greedy same-prompt runs ===")
    outs = {}
    for label, model in (("Q8_0 control", args.control), ("Q4_K v3", args.q4k)):
        if not os.path.exists(os.path.join(ROOT, model)):
            print(f"SKIP {label}: {model} not found")
            outs[label] = None
            continue
        r = run(["./build/asm-llm", "-m", model,
                 "-p", args.prompt, "-n", str(args.n), "-t", "4"])
        assert r.returncode == 0, f"{label} run failed"
        outs[label] = r.stdout.strip()
    if outs.get("Q8_0 control") and outs.get("Q4_K v3"):
        print(f"\nfirst-token/text agreement:")
        print(f"  control first 60 chars: {outs['Q8_0 control'][:60]!r}")
        print(f"  q4k     first 60 chars: {outs['Q4_K v3'][:60]!r}")

    print("\n=== [5/5] decode tok/s (-t 4, medians of 3, serial) ===")
    results = {}
    for label, model in (("Q8_0 control", args.control), ("Q4_K v3", args.q4k)):
        if not os.path.exists(os.path.join(ROOT, model)):
            print(f"SKIP {label}: {model} not found")
            results[label] = None
            continue
        vals = []
        for i in range(3):
            l = wait_idle()
            print(f"  [{label} run {i+1}/3] load1={l:.2f}")
            r = run(["./build/asm-llm", "-m", model,
                     "-p", args.prompt, "-n", str(args.n), "-t", "4"])
            assert r.returncode == 0
            tps = parse_decode_tps(r.stderr)
            assert tps is not None, r.stderr
            vals.append(tps)
            print(f"    -> {tps:.2f} tok/s")
        med = statistics.median(vals)
        results[label] = (vals, med)
        print(f"  {label}: runs={[f'{v:.2f}' for v in vals]} median={med:.2f} tok/s")

    print("\n=== SUMMARY ===")
    for label, res in results.items():
        if res:
            vals, med = res
            print(f"{label}: median decode {med:.2f} tok/s (runs {vals})")
    print("VERIFY_Q4K DONE")


if __name__ == "__main__":
    main()
