#!/usr/bin/env python3
"""llm.asm benchmark suite (WS11).

One owner of timing. Refuses to run concurrently with another benchmark
(mkdir lock + process check), waits for a quiet host, and writes JSON results.

Protocol: 1 warmup + N measured reps, median reported, all samples kept.
Engines: llmasm (built ./build/asm-llm) and llama.cpp (build/llamacpp/llama-bench).

Never invents numbers: if an artifact or binary is missing, the run is recorded
with confidence "n/r" and a reason.
"""
import argparse, json, os, re, statistics, subprocess, sys, tempfile, time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = os.path.join(ROOT, "docs", "cpu-inference", "progress")
LOCK = os.path.join(PROG, ".bench-lock")

MODELS = {
    "qwen3-0.6b-q8_0": {
        "engine": "llmasm",
        "path": os.path.join(ROOT, "models/qwen3-0.6b-q8_0.asmbin"),
        "quant": "Q8_0",
    },
    "qwen3-0.6b-q4k": {
        "engine": "llmasm",
        "path": os.path.join(ROOT, "models/qwen3-0.6b-q4k.asmbin"),
        "quant": "Q4_K",
    },
    "qwen3-1.7b-q8_0": {
        "engine": "llmasm",
        "path": os.path.join(ROOT, "models/qwen3-1.7b-q8_0.asmbin"),
        "quant": "Q8_0",
    },
    "smollm2-360m-q8_0": {
        "engine": "llmasm",
        "path": os.path.join(ROOT, "models/smolLM2-360m-q8_0.asmbin"),
        "quant": "Q8_0",
    },
    "qwen3-1.7b-q4k": {
        "engine": "llmasm",
        "path": os.path.join(ROOT, "models/qwen3-1.7b-q4k.asmbin"),
        "quant": "Q4_K",
    },
    "gguf-qwen3-0.6b-q8_0": {
        "engine": "llamacpp",
        "path": os.path.join(ROOT, "models/gguf/Qwen3-0.6B-Q8_0.gguf"),
        "quant": "Q8_0",
    },
    "gguf-qwen3-0.6b-q4_k_m": {
        "engine": "llamacpp",
        "path": os.path.join(ROOT, "models/gguf/Qwen3-0.6B-Q4_K_M.gguf"),
        "quant": "Q4_K_M",
    },
    "gguf-qwen3-1.7b-q4_k_m": {
        "engine": "llamacpp",
        "path": os.path.join(ROOT, "models/gguf/Qwen3-1.7B-Q4_K_M.gguf"),
        "quant": "Q4_K_M",
    },
    "gguf-smollm2-360m-q4_k_m": {
        "engine": "llamacpp",
        "path": os.path.join(ROOT, "models/gguf/SmolLM2-360M-Instruct-Q4_K_M.gguf"),
        "quant": "Q4_K_M",
    },
}

PROMPT_TEXT = ("Explain in one sentence why a four core laptop CPU runs "
               "small language models faster than a GPU at short prompts.")


def now():
    return datetime.now(timezone.utc).isoformat()


def loadavg():
    try:
        return os.getloadavg()[0]
    except OSError:
        return None


def acquire_lock(wait_s):
    deadline = time.time() + wait_s
    while True:
        try:
            os.makedirs(LOCK, exist_ok=False)
            with open(os.path.join(LOCK, "owner"), "w") as f:
                f.write(json.dumps({"pid": os.getpid(), "at": now()}))
            return True
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(LOCK)
            except OSError:
                age = 0
            if age > 90 * 60:
                print(f"[bench] stealing stale lock ({age/60:.0f} min old)")
                try:
                    os.remove(os.path.join(LOCK, "owner"))
                except OSError:
                    pass
                try:
                    os.rmdir(LOCK)
                except OSError:
                    pass
                continue
            if time.time() >= deadline:
                print("[bench] another benchmark holds the lock; giving up")
                return False
            print(f"[bench] lock held ({age:.0f}s); waiting 15s")
            time.sleep(15)


def release_lock():
    try:
        os.remove(os.path.join(LOCK, "owner"))
    except OSError:
        pass
    try:
        os.rmdir(LOCK)
    except OSError:
        pass


def other_bench_running():
    for pat in ("asm-llm", "llama-bench"):
        if subprocess.run(["pgrep", "-x", pat], capture_output=True).returncode == 0:
            return pat
    return None


def wait_for_quiet(max_wait_s, threshold=0.5):
    start = time.time()
    while time.time() - start < max_wait_s:
        la = loadavg()
        if la is None or la < threshold:
            return True, la
        print(f"[bench] loadavg {la:.2f} >= {threshold}; waiting 30s")
        time.sleep(30)
    return False, loadavg()


def peak_rss_mb(proc):
    """Poll VmHWM for a child process; return peak MB."""
    peak = 0
    status = f"/proc/{proc.pid}/status"
    while proc.poll() is None:
        try:
            with open(status) as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        peak = max(peak, int(line.split()[1]) // 1024)
                        break
        except OSError:
            break
        time.sleep(0.05)
    return peak or None


def parse_llmasm(stderr):
    pre = re.search(r"prefill:\s*(\d+)\s+tok in\s+([\d.]+)\s*ms(?:\s*\(([\d.]+)\s*tok/s)?", stderr)
    dec = re.search(r"decode\s*:\s*(\d+)\s+tok in\s+([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s", stderr)
    out = {"prefill_tps": None, "decode_tps": None, "prefill_tokens": None, "decode_tokens": None}
    if pre:
        out["prefill_tokens"] = int(pre.group(1))
        ms = float(pre.group(2))
        out["prefill_tps"] = float(pre.group(3)) if pre.group(3) else (pre.group(1) and 1000.0 * int(pre.group(1)) / ms)
    if dec:
        out["decode_tokens"] = int(dec.group(1))
        out["decode_tps"] = float(dec.group(3))
    return out


def run_llmasm(model_id, path, threads, gen, timeout=1800):
    cmd = [os.path.join(ROOT, "build/asm-llm"), "-m", path, "-p", PROMPT_TEXT,
           "-n", str(gen), "-t", str(threads)]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rss = peak_rss_mb(proc)
    try:
        _out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        _out, err = proc.communicate()
        return {"ok": False, "reason": "timeout", "wall_s": round(time.time() - t0, 2), "rss_mb": rss}
    res = parse_llmasm(err)
    res.update({"ok": proc.returncode == 0 and res["decode_tps"] is not None,
                "wall_s": round(time.time() - t0, 2), "rss_mb": rss,
                "reason": None if proc.returncode == 0 else f"exit {proc.returncode}"})
    return res


def find_llama_bench():
    import glob as _glob
    for cand in (os.path.join(ROOT, "build/llamacpp/llama-bench"),
                 *_glob.glob(os.path.join(ROOT, "build/llama.cpp-bin/*/llama-bench"))):
        if os.path.isfile(cand):
            return cand
    return None


def run_llamacpp(model_id, path, threads, prompt_tokens, reps, timeout=1800):
    bench = find_llama_bench()
    if not bench:
        return {"ok": False, "reason": "llama-bench missing (build/llamacpp/ or build/llama.cpp-bin/*/)"}
    cmd = [bench, "-m", path, "-p", str(prompt_tokens), "-n", "16",
           "-t", str(threads), "-r", str(reps), "-o", "json"]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rss = peak_rss_mb(proc)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return {"ok": False, "reason": "timeout", "wall_s": round(time.time() - t0, 2), "rss_mb": rss}
    res = {"ok": False, "reason": f"exit {proc.returncode}", "rss_mb": rss,
           "wall_s": round(time.time() - t0, 2)}
    try:
        rows = json.loads(out[out.index("["):])
    except (ValueError, json.JSONDecodeError):
        res["stderr_tail"] = err[-400:]
        return res
    pp = [r["avg_ts"] for r in rows if r.get("n_prompt", 0) > 0]
    tg = [r["avg_ts"] for r in rows if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0]
    if pp:
        res["prefill_tps"] = round(statistics.median(pp), 2)
    if tg:
        res["decode_tps"] = round(statistics.median(tg), 2)
    res["ok"] = bool(pp or tg)
    res["reason"] = None if res["ok"] else "unparsed llama-bench output"
    res["samples"] = [{"n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"),
                       "avg_ts": r.get("avg_ts"), "stddev_ts": r.get("stddev_ts")} for r in rows]
    return res


def write_row(engine, model_id, spec, threads, args, result):
    out_path = os.path.join(PROG, f"bench-{'llmasm' if engine == 'llmasm' else 'llamacpp'}.json")
    try:
        data = json.load(open(out_path))
    except (OSError, json.JSONDecodeError):
        data = {"schema": 1, "protocol": {}, "runs": []}
    data.setdefault("runs", []).append({
        "model_id": model_id,
        "engine": engine,
        "quant": spec["quant"],
        "path": os.path.relpath(spec["path"], ROOT) if os.path.exists(spec["path"]) else spec["path"],
        "model_bytes": os.path.getsize(spec["path"]) if os.path.exists(spec["path"]) else None,
        "threads": threads,
        "prefill_tps": result.get("prefill_tps"),
        "decode_tps": result.get("decode_tps"),
        "rss_mb": result.get("rss_mb"),
        "wall_s": result.get("wall_s"),
        "samples": result.get("samples"),
        "measured_at": now(),
        "loadavg": loadavg(),
        "loaded": bool((loadavg() or 0) >= 0.5),
        "confidence": "measured" if result.get("ok") else "n/r",
        "reason": result.get("reason"),
        "protocol": {"prompt_tokens": args.prompt_tokens, "gen_tokens": args.gen,
                     "reps": args.reps, "warmup": 1},
    })
    data["generated_at"] = now()
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, out_path)
    return out_path


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["llmasm", "llamacpp", "all"], default="llmasm")
    ap.add_argument("--models", nargs="*", default=None, help="model ids; default all for engine")
    ap.add_argument("--threads", default="2,4")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--prompt-tokens", type=int, default=32)
    ap.add_argument("--wait-lock", type=int, default=900)
    ap.add_argument("--wait-load", type=int, default=1800)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ids = args.models or [m for m, s in MODELS.items()
                          if args.engine in ("all", s["engine"])]
    if not ids:
        sys.exit("[bench] no models selected")

    if args.dry_run:
        for i in ids:
            print(i, MODELS[i]["engine"], MODELS[i]["quant"], MODELS[i]["path"],
                  "present" if os.path.exists(MODELS[i]["path"]) else "MISSING")
        return

    busy = other_bench_running()
    if busy:
        sys.exit(f"[bench] refusing: a {busy} process is already running")
    if not acquire_lock(args.wait_lock):
        sys.exit(2)
    try:
        quiet, la = wait_for_quiet(args.wait_load)
        if not quiet:
            print(f"[bench] host stayed loaded (loadavg {la:.2f}); results will be labelled loaded")
        threads_list = [int(t) for t in args.threads.split(",") if t.strip()]
        for model_id in ids:
            spec = MODELS[model_id]
            print(f"\n[bench] {model_id} engine={spec['engine']} quant={spec['quant']}")
            if not os.path.exists(spec["path"]):
                print(f"[bench]   MISSING artifact: {spec['path']} — recording n/r")
                write_row(spec["engine"], model_id, spec, None, args,
                          {"ok": False, "reason": f"missing artifact: {spec['path']}"})
                continue
            for threads in threads_list:
                if spec["engine"] == "llmasm":
                    warm = run_llmasm(model_id, spec["path"], threads, args.gen)
                    reps = [run_llmasm(model_id, spec["path"], threads, args.gen)
                            for _ in range(args.reps)]
                    result = {
                        "ok": all(r.get("ok") for r in reps) and warm.get("ok"),
                        "reason": next((r.get("reason") for r in reps if not r.get("ok")), None),
                        "prefill_tps": med([r.get("prefill_tps") for r in reps]),
                        "decode_tps": med([r.get("decode_tps") for r in reps]),
                        "rss_mb": max([r.get("rss_mb") or 0 for r in reps + [warm]] or [0]) or None,
                        "wall_s": round(sum(r.get("wall_s") or 0 for r in reps), 2),
                        "samples": [{k: r.get(k) for k in ("prefill_tps", "decode_tps", "wall_s", "rss_mb")}
                                    for r in reps],
                    }
                else:
                    result = run_llamacpp(model_id, spec["path"], threads, args.prompt_tokens, args.reps)
                outp = write_row(spec["engine"], model_id, spec, threads, args, result)
                print(f"[bench]   t={threads} prefill={result.get('prefill_tps')} "
                      f"decode={result.get('decode_tps')} rss={result.get('rss_mb')}MB "
                      f"ok={result.get('ok')} -> {os.path.basename(outp)}")
                time.sleep(2)
    finally:
        release_lock()
    print("\n[bench] done")


if __name__ == "__main__":
    main()
