#!/usr/bin/env python3
"""FastMCP server: official llama.cpp benchmarks under a per-model time budget.

Default profile (user budget, 2026-12-11): 120 s/model, 3 thread counts x 3 reps.
Components, all official tools already in the repo build:
  1. llama-bench throughput (pp256/tg64, reps in-process) per thread count
  2. llama-perplexity on a bounded wikitext-2 valid slice (quality proxy)
  3. scripts/eval-small-models.sh 10-question smoke battery (correctness gate,
     NOT a ranking metric) -- OPT-IN ONLY (include_smoke=False by default)

Budget allocation (WS8 fix, 2026-12-11 measured on 0.6B Q4_K_M, idle host):
the old code derived each component's timeout independently from the
remaining budget (bench <=50 s, ppl <=30 s, smoke <=45 s), so one component
could eat the next one's share and the 120 s budget was overrun; the smoke
battery timed out at its 45 s cap on every recorded run. Now the allocator
reserves ppl + smoke shares FIRST, bench gets the remainder split adaptively
across thread counts, and a component that cannot fit its reserve is
SKIP_BUDGET before it starts (never a mid-run TIMEOUT as the normal path):

  - perplexity reserve 15 s   (measured 8.7-11.9 s, 32KB slice, ctx512)
  - smoke reserve 60 s        (battery is 30-90 s/model per the guide and
                               never finished inside 45 s; 60 s is the floor,
                               hence opt-in/default-off: with the default
                               2,4,8-thread profile (measured ~85 s) + ppl,
                               smoke cannot honestly fit in 120 s)
  - bench pool = budget - 3 s safety margin - reserves, split across the
    requested thread counts (measured pp256/tg64 reps=3: t2 ~23 s,
    t4 ~17-20 s, t8 ~42 s under load on this 4-core box)
  - if the bench pool falls below 8 s/thread, smoke is dropped first, then
    perplexity, each recorded in payload["allocation"]["dropped"]

Load gate: benchmarks are only valid on an idle host (see
docs/cpu-inference/benchmarking-guide.md). run_benchmark refuses to start
when the 1-minute load average is >= 0.2 unless allow_loaded=True is passed
explicitly (recorded in the payload). Timeouts/skips are recorded as rows,
never silently dropped. Results persist to
docs/cpu-inference/data/benchmark-findings.jsonl (dated) and
bench-official-default.tsv.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("bench-analysis")

ROOT = Path(__file__).resolve().parents[2]
BIN_DIR = ROOT / "build" / "llama.cpp-bin" / "llama-b12816-bin-ubuntu-x64"
DATA_DIR = ROOT / "docs" / "cpu-inference" / "data"
FINDINGS_PATH = DATA_DIR / "benchmark-findings.jsonl"
TSV_PATH = DATA_DIR / "bench-official-default.tsv"
CORPUS = ROOT / "data" / "ppl" / "wikitext-2-raw" / "wiki.valid.raw"
EVAL_SCRIPT = ROOT / "scripts" / "eval-small-models.sh"

# --- Budget allocator constants (seconds; measured values in module docstring) ---
LOAD_GATE_THRESHOLD = 0.2   # refuse to benchmark at/above this 1-min loadavg
PPL_RESERVE_S = 15.0        # llama-perplexity share, reserved first
SMOKE_RESERVE_S = 60.0      # eval-small-models share when explicitly enabled
BUDGET_MARGIN_S = 3.0       # safety margin kept inside budget_s (persist etc.)
MIN_BENCH_THREAD_S = 15.0   # below this per-thread cap, emit SKIP_BUDGET
                            # (fastest measured pp256/tg64 reps=3 here is ~17s at t4;
                            #  below 15s a thread count cannot finish, so drop smoke/ppl
                            #  reserves first, else SKIP_BUDGET the bench row)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _env() -> dict[str, str]:
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = str(BIN_DIR) + (":" + e["LD_LIBRARY_PATH"] if e.get("LD_LIBRARY_PATH") else "")
    return e


def _loadavg1() -> float | None:
    """1-minute load average from /proc/loadavg (None if unavailable)."""
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return None


def _host_state() -> dict[str, Any]:
    out: dict[str, Any] = {"loadavg_1m": _loadavg1()}
    for key, cmd in (("uptime", ["uptime"]), ("free_m", ["free", "-m"])):
        try:
            out[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as e:
            out[key] = f"unavailable: {e}"
    return out


def _allocate_budget(budget_s: float, thread_list: list[str],
                     include_perplexity: bool, include_smoke: bool) -> dict[str, Any]:
    """Reserve ppl/smoke shares first; bench gets the remainder.

    Returns the allocation record (also stored in the payload) plus the
    effective reserves. If the bench pool drops below MIN_BENCH_THREAD_S per
    requested thread count, smoke is dropped first, then perplexity, so the
    primary throughput measurement is what survives a small budget.
    """
    margin = min(BUDGET_MARGIN_S, max(0.0, budget_s * 0.1))
    usable = max(0.0, budget_s - margin)
    # No corpus -> no perplexity work to reserve for (row reports SKIP later).
    ppl_reserve = PPL_RESERVE_S if (include_perplexity and CORPUS.exists()) else 0.0
    smoke_reserve = SMOKE_RESERVE_S if include_smoke else 0.0
    dropped: dict[str, str] = {}
    n_threads = max(1, len(thread_list))

    def bench_pool() -> float:
        return usable - ppl_reserve - smoke_reserve

    if smoke_reserve and bench_pool() < MIN_BENCH_THREAD_S * n_threads:
        dropped["smoke"] = (f"bench pool {bench_pool():.0f}s < {MIN_BENCH_THREAD_S:.0f}s/thread "
                            f"x{n_threads} after {SMOKE_RESERVE_S:.0f}s smoke reserve")
        smoke_reserve = 0.0
    if ppl_reserve and bench_pool() < MIN_BENCH_THREAD_S * n_threads:
        dropped["perplexity"] = (f"bench pool {bench_pool():.0f}s < {MIN_BENCH_THREAD_S:.0f}s/thread "
                                 f"x{n_threads} after {PPL_RESERVE_S:.0f}s perplexity reserve")
        ppl_reserve = 0.0

    pool = max(0.0, bench_pool())
    return {
        "budget_s": budget_s,
        "margin_s": round(margin, 2),
        "ppl_reserve_s": ppl_reserve,
        "smoke_reserve_s": smoke_reserve,
        "bench_pool_s": round(pool, 2),
        "threads": thread_list,
        "bench_per_thread_initial_cap_s": round(pool / n_threads, 2),
        "dropped": dropped,
    }


def _parse_bench_md(text: str) -> list[dict[str, str]]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("|") or "t/s" in line or "---" in line:
            continue
        fields = [c.strip() for c in line.split("|")]
        # ['', model, size, params, backend, threads, test, t/s, '']
        if len(fields) >= 8 and fields[6] and fields[7]:
            tps = fields[7].split()
            rows.append({
                "test": fields[6],
                "tok_s": tps[0] if tps else "?",
                "sd": tps[2] if len(tps) > 2 else "",
            })
    return rows


def _persist(payload: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": payload["_timestamp"], "tool": "run_benchmark",
           "model": payload["model"], "elapsed_s": payload["elapsed_s"],
           "budget_s": payload["budget_s"], "budget_exceeded": payload["budget_exceeded"],
           "host": payload["host"], "allocation": payload.get("allocation"),
           "load_gate": payload.get("load_gate"), "rows": rows}
    with FINDINGS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    write_header = not TSV_PATH.exists()
    with TSV_PATH.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        if write_header:
            w.writerow(["timestamp", "model", "component", "threads", "metric", "value", "unit", "status", "elapsed_s", "note"])
        for r in rows:
            w.writerow([payload["_timestamp"], payload["model"], r["component"], r["threads"],
                        r["metric"], r["value"], r["unit"], r["status"], r["elapsed_s"], r["note"]])


@mcp.tool()
def bench_health() -> dict[str, Any]:
    """Check the local llama.cpp tools exist; no benchmarking."""
    tools = {}
    for name in ("llama-bench", "llama-perplexity", "llama-cli"):
        p = BIN_DIR / name
        tools[name] = {"present": p.exists(), "path": str(p)}
    return {"bin_dir": str(BIN_DIR), "tools": tools, "corpus_present": CORPUS.exists(),
            "eval_script_present": EVAL_SCRIPT.exists(), "loadavg_1m": _loadavg1(),
            "timestamp": _now_iso()}


@mcp.tool()
def run_benchmark(
    model: str,
    threads: str = "2,4,8",
    reps: int = 3,
    budget_s: int = 120,
    prompt_tokens: int = 256,
    gen_tokens: int = 64,
    include_perplexity: bool = True,
    ppl_chunks: int = 1,
    ppl_ctx: int = 512,
    include_smoke: bool = False,
    allow_loaded: bool = False,
) -> dict[str, Any]:
    """Run the official benchmark profile for one GGUF within `budget_s` seconds.

    Default: threads 2,4,8 x reps 3 (llama-bench pp256/tg64), 1-chunk
    perplexity, smoke battery OFF (opt-in: it needs a >=60s reserve and does
    not honestly fit the 120s default profile alongside 2,4,8 threads).

    Budget is allocated up front (see _allocate_budget): perplexity (15s) and
    smoke (60s, if enabled) reserves are held back first, llama-bench gets
    the remainder split across thread counts. A component that cannot fit
    its reserve is recorded as SKIP_BUDGET before starting; TIMEOUT now means
    a component genuinely overran its allocated share. Refuses to start when
    the 1-minute load average is >= 0.2 unless allow_loaded=True.
    Results persist dated to benchmark-findings.jsonl + bench-official-default.tsv.
    """
    start = time.monotonic()
    deadline = start + budget_s
    model_path = Path(model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    rows: list[dict[str, Any]] = []

    def remaining() -> float:
        return deadline - time.monotonic()

    def add(component, thr, metric, value, unit, status, t_start, note=""):
        rows.append({"component": component, "threads": thr, "metric": metric,
                     "value": value, "unit": unit, "status": status,
                     "elapsed_s": round(time.monotonic() - t_start, 2), "note": note})

    host = _host_state()
    load1 = host["loadavg_1m"]
    load_gate = {"loadavg_1m": load1, "threshold": LOAD_GATE_THRESHOLD,
                 "allow_loaded": allow_loaded, "refused": False}
    if not model_path.exists():
        payload = {"model": str(model_path), "error": "model not found",
                   "timestamp": _now_iso(), "_timestamp": _now_iso()}
        return payload
    if load1 is not None and load1 >= LOAD_GATE_THRESHOLD and not allow_loaded:
        load_gate["refused"] = True
        ts = _now_iso()
        return {"model": str(model_path), "error": "load_gate",
                "detail": (f"1-min loadavg {load1:.2f} >= {LOAD_GATE_THRESHOLD}: "
                           "benchmarks require an idle host; retry when idle or "
                           "pass allow_loaded=True to override explicitly"),
                "timestamp": ts, "_timestamp": ts,
                "elapsed_s": round(time.monotonic() - start, 2),
                "budget_s": budget_s, "budget_exceeded": False,
                "host": host, "load_gate": load_gate, "rows": rows}

    thread_list = [t.strip() for t in threads.split(",") if t.strip()]
    alloc = _allocate_budget(float(budget_s), thread_list, include_perplexity, include_smoke)
    ppl_reserve = alloc["ppl_reserve_s"]
    smoke_reserve = alloc["smoke_reserve_s"]
    margin = alloc["margin_s"]
    bench_end = start + alloc["bench_pool_s"]
    dropped = alloc["dropped"]

    # Warm page cache for this model only (inside the margin/bench pool).
    try:
        with model_path.open("rb") as f:
            while f.read(1024 * 1024):
                pass
    except Exception:
        pass

    for idx, t in enumerate(thread_list):
        t0 = time.monotonic()
        threads_left = len(thread_list) - idx
        # Adaptive equal split of the remaining bench pool: a thread that
        # finishes early leaves its unused share to the remaining threads,
        # and the bench phase can never run past bench_end (which holds
        # back the ppl/smoke reserves + margin).
        timeout_s = (bench_end - time.monotonic()) / threads_left
        if timeout_s < MIN_BENCH_THREAD_S:
            add("llama-bench", t, "throughput", "SKIP", "-", "SKIP_BUDGET", t0,
                f"bench pool exhausted (per-thread cap {timeout_s:.1f}s < {MIN_BENCH_THREAD_S:.0f}s)")
            continue
        try:
            r = subprocess.run(
                [str(BIN_DIR / "llama-bench"), "-m", str(model_path),
                 "-p", str(prompt_tokens), "-n", str(gen_tokens),
                 "-t", t, "-r", str(reps), "-o", "md"],
                capture_output=True, text=True, timeout=timeout_s, env=_env())
            parsed = _parse_bench_md(r.stdout)
            if parsed:
                for p in parsed:
                    add("llama-bench", t, f"{p['test']}_tok_s", p["tok_s"], "tok/s", "OK", t0,
                        f"sd={p['sd']} reps={reps} pp{prompt_tokens}/tg{gen_tokens} cap={timeout_s:.0f}s")
            else:
                add("llama-bench", t, "throughput", "NO_PARSE", "-", "ERROR", t0,
                    (r.stderr or r.stdout)[:300])
        except subprocess.TimeoutExpired:
            add("llama-bench", t, "throughput", "TIMEOUT", "-", "TIMEOUT", t0,
                f"timeout {timeout_s:.0f}s at {t} threads (allocated bench share)")

    if include_perplexity:
        t0 = time.monotonic()
        if "perplexity" in dropped:
            add("llama-perplexity", "4", "ppl", "SKIP", "-", "SKIP_BUDGET", t0,
                f"dropped by allocator: {dropped['perplexity']}")
        elif remaining() < ppl_reserve + smoke_reserve + margin:
            add("llama-perplexity", "4", "ppl", "SKIP", "-", "SKIP_BUDGET", t0,
                f"remaining budget {remaining():.1f}s < ppl reserve {ppl_reserve:.0f}s + smoke reserve {smoke_reserve:.0f}s + margin {margin:.0f}s")
        elif not CORPUS.exists():
            add("llama-perplexity", "4", "ppl", "SKIP", "-", "SKIP", t0, "corpus slice unavailable")
        else:
            slice_path = None
            try:
                with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as tf:
                    tf.write(CORPUS.read_bytes()[:32768])
                    slice_path = tf.name
                # Cap at the reserved share so perplexity cannot eat smoke's.
                timeout_s = min(ppl_reserve, remaining() - smoke_reserve - margin)
                r = subprocess.run(
                    [str(BIN_DIR / "llama-perplexity"), "-m", str(model_path),
                     "-f", slice_path, "-c", str(ppl_ctx), "-t", "4",
                     "--chunks", str(ppl_chunks)],
                    capture_output=True, text=True, timeout=timeout_s, env=_env())
                val = "?"
                for line in (r.stdout + r.stderr).splitlines():
                    if "Final estimate" in line and "PPL =" in line:
                        val = line.split("PPL =")[1].strip().split()[0]
                status = "OK" if val != "?" else "ERROR"
                add("llama-perplexity", "4", "ppl", val, "ppl", status, t0,
                    f"wikitext2-valid 32KB slice chunks={ppl_chunks} ctx={ppl_ctx} cap={timeout_s:.0f}s")
            except subprocess.TimeoutExpired:
                add("llama-perplexity", "4", "ppl", "TIMEOUT", "-", "TIMEOUT", t0,
                    f"perplexity timeout at allocated {PPL_RESERVE_S:.0f}s share")
            finally:
                if slice_path:
                    Path(slice_path).unlink(missing_ok=True)

    if include_smoke:
        t0 = time.monotonic()
        if "smoke" in dropped:
            add("eval-small-models", "4", "pass", "SKIP", "-", "SKIP_BUDGET", t0,
                f"dropped by allocator: {dropped['smoke']}")
        elif remaining() < SMOKE_RESERVE_S + margin:
            # Never start the battery unless its full reserve remains: a
            # mid-run TIMEOUT here would be the normal path, not an anomaly.
            add("eval-small-models", "4", "pass", "SKIP", "-", "SKIP_BUDGET", t0,
                f"remaining budget {remaining():.1f}s < smoke reserve {SMOKE_RESERVE_S:.0f}s + margin {margin:.0f}s")
        else:
            # Last component: it may use all remaining slack beyond its
            # reserve, but never past budget minus the safety margin.
            timeout_s = remaining() - margin
            try:
                r = subprocess.run(
                    ["sh", str(EVAL_SCRIPT), str(BIN_DIR), str(model_path)],
                    capture_output=True, text=True, timeout=timeout_s, cwd=str(ROOT), env=_env())
                passes = sum(1 for ln in r.stdout.splitlines() if "\tPASS\t" in ln)
                add("eval-small-models", "4", "pass", str(passes), "count", "OK", t0,
                    "10-question smoke battery (not a ranking metric)")
            except subprocess.TimeoutExpired:
                add("eval-small-models", "4", "pass", "TIMEOUT", "-", "TIMEOUT", t0,
                    f"smoke timeout {timeout_s:.0f}s (battery exceeded all remaining budget)")
    else:
        t0 = time.monotonic()
        add("eval-small-models", "4", "pass", "SKIP", "-", "SKIP_BUDGET", t0,
            "smoke disabled by default (include_smoke=False): battery needs >=60s reserve; "
            "re-run with include_smoke=True and a budget that fits bench+ppl+60s")

    elapsed = round(time.monotonic() - start, 2)
    ts = _now_iso()
    payload: dict[str, Any] = {
        "model": str(model_path), "timestamp": ts, "_timestamp": ts,
        "elapsed_s": elapsed, "budget_s": budget_s,
        "budget_exceeded": elapsed > budget_s,
        "host": host, "allocation": alloc, "load_gate": load_gate, "rows": rows,
        "findings_path": str(FINDINGS_PATH), "tsv_path": str(TSV_PATH),
    }
    try:
        _persist(payload, rows)
    except Exception as e:
        payload["persist_error"] = f"{type(e).__name__}: {e}"
    return payload


@mcp.tool()
def list_results(limit: int = 20, model_contains: str = "") -> dict[str, Any]:
    """Newest benchmark findings first, from the dated persistent log."""
    rows: list[dict[str, Any]] = []
    if FINDINGS_PATH.exists():
        for line in FINDINGS_PATH.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if model_contains and model_contains not in str(row.get("model", "")):
                continue
            rows.append(row)
    rows.reverse()
    return {"path": str(FINDINGS_PATH), "count_total": len(rows),
            "count_returned": min(limit, len(rows)), "findings": rows[:limit]}


if __name__ == "__main__":
    mcp.run(transport="stdio")
