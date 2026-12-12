#!/usr/bin/env python3
"""FastMCP server: official llama.cpp benchmarks under a per-model time budget.

Default profile (user budget, 2026-12-11): 120 s/model, 3 thread counts x 3 reps.
Components, all official tools already in the repo build:
  1. llama-bench throughput (pp256/tg64, reps in-process) per thread count
  2. llama-perplexity on a bounded wikitext-2 valid slice (quality proxy)
  3. scripts/eval-small-models.sh 10-question smoke battery (correctness gate,
     NOT a ranking metric)

Every component runs under an explicit timeout derived from the remaining
budget. Timeouts/skips are recorded as rows, never silently dropped. Results
persist to docs/cpu-inference/data/benchmark-findings.jsonl (dated) and
bench-official-default.tsv. Benchmarks must run serially on an idle host --
see docs/cpu-inference/benchmarking-guide.md.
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _env() -> dict[str, str]:
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = str(BIN_DIR) + (":" + e["LD_LIBRARY_PATH"] if e.get("LD_LIBRARY_PATH") else "")
    return e


def _host_state() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, cmd in (("uptime", ["uptime"]), ("free_m", ["free", "-m"])):
        try:
            out[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as e:
            out[key] = f"unavailable: {e}"
    return out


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
           "host": payload["host"], "rows": rows}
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
            "eval_script_present": EVAL_SCRIPT.exists(), "timestamp": _now_iso()}


@mcp.tool()
def run_benchmark(
    model: str,
    threads: str = "4",
    reps: int = 3,
    budget_s: int = 120,
    prompt_tokens: int = 256,
    gen_tokens: int = 64,
    include_perplexity: bool = True,
    ppl_chunks: int = 1,
    ppl_ctx: int = 512,
    include_smoke: bool = True,
) -> dict[str, Any]:
    """Run the official benchmark profile for one GGUF within `budget_s` seconds.

    Default: threads 2,4,8 x reps 3 (llama-bench pp256/tg64), 1-chunk
    perplexity, 10-question smoke battery. Components that would overrun the
    remaining budget are recorded as SKIP_BUDGET; hard timeouts as TIMEOUT.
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
    if not model_path.exists():
        payload = {"model": str(model_path), "error": "model not found",
                   "timestamp": _now_iso(), "_timestamp": _now_iso()}
        return payload

    # Warm page cache for this model only.
    try:
        with model_path.open("rb") as f:
            while f.read(1024 * 1024):
                pass
    except Exception:
        pass

    thread_list = [t.strip() for t in threads.split(",") if t.strip()]
    for t in thread_list:
        t0 = time.monotonic()
        if remaining() < 8:
            add("llama-bench", t, "throughput", "SKIP", "-", "SKIP_BUDGET", t0, "remaining budget <8s")
            continue
        timeout_s = max(5.0, min(50.0, remaining() - 5))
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
                        f"sd={p['sd']} reps={reps} pp{prompt_tokens}/tg{gen_tokens}")
            else:
                add("llama-bench", t, "throughput", "NO_PARSE", "-", "ERROR", t0,
                    (r.stderr or r.stdout)[:300])
        except subprocess.TimeoutExpired:
            add("llama-bench", t, "throughput", "TIMEOUT", "-", "TIMEOUT", t0,
                f"timeout {timeout_s:.0f}s at {t} threads")

    if include_perplexity:
        t0 = time.monotonic()
        if remaining() < 12:
            add("llama-perplexity", "4", "ppl", "SKIP", "-", "SKIP_BUDGET", t0, "remaining budget <12s")
        elif not CORPUS.exists():
            add("llama-perplexity", "4", "ppl", "SKIP", "-", "SKIP", t0, "corpus slice unavailable")
        else:
            slice_path = None
            try:
                with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as tf:
                    tf.write(CORPUS.read_bytes()[:32768])
                    slice_path = tf.name
                timeout_s = max(5.0, min(30.0, remaining() - 5))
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
                    f"wikitext2-valid 32KB slice chunks={ppl_chunks} ctx={ppl_ctx}")
            except subprocess.TimeoutExpired:
                add("llama-perplexity", "4", "ppl", "TIMEOUT", "-", "TIMEOUT", t0, "perplexity timeout")
            finally:
                if slice_path:
                    Path(slice_path).unlink(missing_ok=True)

    if include_smoke:
        t0 = time.monotonic()
        if remaining() < 10:
            add("eval-small-models", "4", "pass", "SKIP", "-", "SKIP_BUDGET", t0, "remaining budget <10s")
        else:
            timeout_s = max(5.0, min(45.0, remaining() - 2))
            try:
                r = subprocess.run(
                    ["sh", str(EVAL_SCRIPT), str(BIN_DIR), str(model_path)],
                    capture_output=True, text=True, timeout=timeout_s, cwd=str(ROOT), env=_env())
                passes = sum(1 for ln in r.stdout.splitlines() if "\tPASS\t" in ln)
                add("eval-small-models", "4", "pass", str(passes), "count", "OK", t0,
                    "10-question smoke battery (not a ranking metric)")
            except subprocess.TimeoutExpired:
                add("eval-small-models", "4", "pass", "TIMEOUT", "-", "TIMEOUT", t0,
                    f"smoke timeout {timeout_s:.0f}s")

    elapsed = round(time.monotonic() - start, 2)
    ts = _now_iso()
    payload: dict[str, Any] = {
        "model": str(model_path), "timestamp": ts, "_timestamp": ts,
        "elapsed_s": elapsed, "budget_s": budget_s,
        "budget_exceeded": elapsed > budget_s,
        "host": host, "rows": rows,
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
