#!/usr/bin/env python3
"""Render the 10-agent program dashboard from estimates.jsonl (persistent).

Source of truth: docs/cpu-inference/progress/estimates.jsonl (append-only).
Output: docs/cpu-inference/progress/dashboard.html (same file the artifact
link serves; re-publish with the artifact tool after running).

Bayesian model (see dashboard-format.md): pooled log-error posterior per
phase class; headline remaining = p90 = p50_left * exp(mu + 1.28*sqrt(var +
s0^2/(n+1))). Rows with kind=actual carry actual_min/est_min_p50/est_error.

Usage: python3 scripts/render_dashboard.py [--jsonl PATH] [--out PATH]
Coordinator: run after every collection, then artifact_publish v-next.
"""
import argparse, html, json, math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIORS = {"kernel": (0.35, 0.55), "bench": (0.20, 0.50), "probe": (0.15, 0.45),
          "docs": (0.15, 0.45), "prep": (0.15, 0.45)}
ORDER = ["ws1", "ws8", "ws3", "ws7", "ws9", "ws10", "ws2", "ws4", "ws5", "ws6"]
STATUS = {
 "ws1": ("Q4_K finish+verify", "MERGED 40b74a8 · v3 frozen"),
 "ws8": ("Bench MCP budget fix", "MERGED ad7eab2 · budget proven 114.6s/120s (contention t2 TIMEOUT)"),
 "ws3": ("IQ/TQ prototype", "collected · conditional GO (synthetic only)"),
 "ws7": ("LoRA merge prototype", "collected · merge-at-export wins"),
 "ws9": ("Qwen3.8/Qwen4 gate", "collected · NO-GO verdict"),
 "ws10": ("Docs consolidation", "MERGED 422208b"),
 "ws2": ("K-quants impl", "MERGED 90003c8 · unit-proven vs ggml-exact oracle; tok/s unmeasured (host busy)"),
 "ws4": ("No-QK-norm impl", "MERGED 580242f · SmolLM2 gate PASS (legacy-exact, chat smoke ok)"),
 "ws5": ("Specials/EOS impl", "MERGED 8afcf8c · Qwen3 byte-identity gate PASS"),
 "ws6": ("GGUF loader probe", "collected · packed-v3 29/35 provisional"),
}
WAVE = {"ws1": 1, "ws8": 1, "ws3": 1, "ws7": 1, "ws9": 1, "ws10": 1,
        "ws2": "2-prep→impl", "ws4": "2-prep→impl", "ws5": "2-prep→impl", "ws6": "2-probe"}
WSDEF = {
 "ws1": "Native Q4_K v3 kernel finish + exporter + oracle verify; freezes the format",
 "ws8": "Bench MCP 120s/model budget allocator + load gate",
 "ws3": "IQ1/IQ2/IQ3/TQ codebook dequantizer prototype (Python oracle)",
 "ws7": "LoRA merge-at-export vs runtime spike",
 "ws9": "Qwen3.8/Qwen4 hardware/gate checks + arch delta",
 "ws10": "Documentation consolidation + requests log",
 "ws2": "Q5_K/Q2_K/Q3_K kernels (same pattern as Q4_K)",
 "ws4": "No-QK-norm Llama branch (SmolLM2/Qwen2.5 layout)",
 "ws5": "Per-model specials/EOS ids in .asmbin header",
 "ws6": "Direct-GGUF loader vs packed-v3 decision",
}
# Official usage: delivery reports carry total_tokens ONLY. Per-delegate
# input/output/cache splits are NOT recorded in any log accessible here
# (parent transcript usage blocks = coordinator turns). Splits below are
# therefore shown as "n/r" (not recorded) — never estimated/invented.
# Price: meta/muse-ember-1.1:free is FREE tier -> actual $0.00 for every agent.
# A priced-equivalent reference column (paid list rates) is kept for comparison
# only and labelled as such.
# Format: (total, tools, dur_ms, agent_type, in, out, cacheR, priced_equiv_usd)
# in/out/cacheR = None means not recorded officially.
USAGE = {
 "ws1": (12337829, 119, 2986864, "ember-free", None, None, None, 3.43),
 "ws8": (1065843, 29, 2066824, "ember-free", None, None, None, 0.30),
 "ws3": (4440155, 54, 2681740, "ember-free", None, None, None, 1.24),
 "ws7": (1701208, 34, 2137116, "ember-free", None, None, None, 0.47),
 "ws9": (1205509, 30, 1775524, "ember-free", None, None, None, 0.34),
 "ws10": (367580, 11, 383176, "ember-free", None, None, None, 0.10),
 "ws2": (20772381, 140, 2881818, "ember-free", None, None, None, 5.79),
 "ws4": (10061044, 119, 3227076, "ember-free", None, None, None, 2.81),
 "ws5": (11086352, 101, 2904622, "ember-free", None, None, None, 3.09),
 "ws6": (2328368, 43, 2607351, "ember-free", None, None, None, 0.65),
}
def fmtk(n):
    if n is None: return "n/r"
    n = float(n or 0)
    if n >= 1_000_000: return f"{n/1_000_000:.2f}M"
    if n >= 1_000: return f"{n/1_000:.1f}k"
    return f"{n:.0f}"
# Done is derived from data (an `actual` row exists), never from done_frac on
# the latest row — lesson rows carry done_frac=None and must not un-done work.

def load_rows(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try: rows.append(json.loads(line))
            except Exception as e: print(f"WARN bad jsonl row skipped: {e}")
    return rows

def posterior(cls, actuals):
    pool = [r for r in actuals if r.get("phase_class") == cls]
    if len(pool) < 2: pool = actuals
    mu0, s0 = PRIORS.get(cls, (0.15, 0.45))
    if not pool: return mu0, s0 * s0, 0
    errs = [math.log(r["actual_min"] / r["est_min_p50"]) for r in pool]
    n = len(errs); m = sum(errs) / n
    var = sum((e - m) ** 2 for e in errs) / n if n > 1 else 0.16
    var = max(0.04, min(0.64, var))
    mu = (n * m / var + mu0 / s0 ** 2) / (n / var + 1 / s0 ** 2)
    return mu, var, n

def parse(ts, now):
    try: return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception: return now

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(ROOT / "docs/cpu-inference/progress/estimates.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "docs/cpu-inference/progress/dashboard.html"))
    args = ap.parse_args()
    rows = load_rows(args.jsonl)
    now = datetime.now(timezone.utc)
    actuals = [r for r in rows if r.get("kind") == "actual" and r.get("actual_min") and r.get("est_min_p50")]
    latest = {}
    for r in rows: latest[r["ws"]] = r
    cards, running, p90s = [], 0, []
    for ws in ORDER:
        r = latest.get(ws, {})
        title, state = STATUS[ws]
        done = any(x["ws"] == ws and x.get("kind") == "actual" for x in rows)
        cls = r.get("phase_class", "docs")
        mu, var, n = posterior(cls, actuals)
        s0 = PRIORS.get(cls, (0.15, 0.45))[1]
        factor = math.exp(mu + 1.28 * math.sqrt(var + s0 * s0 / (n + 1)))
        if not done: running += 1
        # Running-time only: delegate-reported elapsed_min (never now-started_at,
        # which counts machine-off / crash-dead wall-clock). Fallback 0.
        elapsed = max((x.get("elapsed_min") or 0) for x in rows if x["ws"] == ws) if rows else 0
        remain = 0.0 if done else max(0.0, (r.get("est_min_p50") or 30) - elapsed)
        p90 = remain * factor; p90s.append(p90)
        pct = 100 if done else min(99, int(elapsed / max(1, (r.get("est_min_p50") or 30)) * 100))
        color = "#2ecc71" if done else "#f9a825"
        wrows = [x for x in rows if x["ws"] == ws]
        started = min((x.get("started_at") or "—") for x in wrows) if wrows else "—"
        stopped = r.get("ts", "—") if done else "running"
        tot, tools, durms, atype, ein, eout, ecache, eprice = USAGE.get(ws, (0, 0, 0, "—", 0, 0, 0, 0.0))
        cards.append(f"""<div class="card" style="border-left:4px solid {color}"><h3>{ws.upper()} · {html.escape(title)} <span class="wave">Wave {WAVE[ws]}</span></h3>
<div class="sub">{html.escape(state)} · class {cls}</div>
<div class="def">{html.escape(WSDEF[ws])}</div>
<div class="bar"><div class="fill" style="width:{pct}%;background:{color}"></div></div>
<div class="nums"><span>{pct}%</span><span>run {elapsed:.0f}m</span><span>p50 left {remain:.0f}m</span><b>p90 left {p90:.0f}m</b></div>
<div class="meta">[{html.escape(atype)}] start {html.escape(started)} · stop {html.escape(stopped)} · {fmtk(tot)} tok (in {fmtk(ein)} / out {fmtk(eout)} / cacheR {fmtk(ecache)}) · {tools} tools · {durms/60000:.1f}m wall · $0.00 actual (free tier; ~${eprice:.2f} priced-equiv ref)</div>
<div class="note">{html.escape((r.get('note') or '')[:220])}</div>
<div class="est">Bayes x{factor:.2f} (mu={mu:.2f}, var={var:.2f}, n={n} pooled actuals)</div></div>""")
    # Token-usage panels: per-agent bars + program totals (delegate-reported totals;
    # in/out/cache split and price are labelled estimates — see USAGE comment).
    tok_rows = sorted(((ws,) + USAGE[ws] for ws in ORDER if ws in USAGE), key=lambda t: -t[1])
    maxtok = tok_rows[0][1] if tok_rows else 1
    tot_tok = sum(t[1] for t in tok_rows); tot_tools = sum(t[2] for t in tok_rows)
    tot_wall = sum(t[3] for t in tok_rows); tot_price = sum(t[8] for t in tok_rows)
    tok_html = "".join(
        f'<div class="tokrow"><span class="tokws">{ws.upper()}<br><small>{atype}</small></span>'
        f'<div class="tokbar"><div class="tokfill" style="width:{100*t/maxtok:.0f}%"></div></div>'
        f'<span class="tokval"><b>{fmtk(t)}</b> tok · in {fmtk(ein)} / out {fmtk(eout)} / cacheR {fmtk(ecache)} · {tools} tools · {dur/60000:.1f}m · $0.00 actual · ~${price:.2f} priced-equiv</span></div>'
        for ws, t, tools, dur, atype, ein, eout, ecache, price in tok_rows)
    act_html = "".join(
        f"<li><b>{html.escape(str(r['ws']).upper())}</b> actual {r['actual_min']:.0f}m vs p50 {r.get('est_min_p50')}m "
        f"(err {r.get('est_error')}) — {html.escape(r.get('error_cause') or '')}: {html.escape((r.get('note') or '')[:180])}</li>"
        for r in actuals) or "<li>none yet</li>"
    les = [r for r in rows if r.get("kind") == "lesson"]
    les_html = "".join(
        f"<li><b>{html.escape(str(r['ws']).upper())}</b> [{html.escape(r.get('error_cause') or '')}] {html.escape((r.get('note') or '')[:260])}</li>"
        for r in les[-8:]) or "<li>none yet</li>"
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>llm.asm 10-agent program — live dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;background:#0f1115;color:#e6e6e6}}h1{{font-size:20px}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}}.card{{background:#1a1d24;border:1px solid #2b2f3a;border-radius:10px;padding:14px}}.card h3{{margin:0 0 4px;font-size:15px}}.wave{{background:#2b2f3a;border-radius:4px;padding:1px 6px;font-size:11px;color:#9aa3b2}}.sub{{color:#9aa3b2;font-size:12px;margin-bottom:8px}}.def{{font-size:12px;color:#c8d0dc;margin-bottom:6px}}.bar{{height:8px;background:#2b2f3a;border-radius:4px;overflow:hidden;margin:8px 0}}.fill{{height:100%}}.nums{{display:flex;gap:12px;font-size:12px;flex-wrap:wrap}}.meta{{font-size:11px;color:#9aa3b2;margin-top:4px}}.tokrow{{display:flex;align-items:center;gap:10px;margin:5px 0;font-size:12px}}.tokws{{width:44px;font-weight:700}}.tokbar{{flex:1;height:12px;background:#2b2f3a;border-radius:6px;overflow:hidden}}.tokfill{{height:100%;background:#4f9cf9}}.tokval{{width:230px;color:#c8d0dc}}.note{{font-size:13px;margin:8px 0}}.est{{font-size:11px;color:#9aa3b2}}section{{margin-top:22px}}li{{margin:4px 0;font-size:13px}}.big{{font-size:15px}}table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #2b2f3a;padding:5px 10px;text-align:left}}</style></head>
<body><h1>llm.asm — 10-agent worktree program · live dashboard</h1>
<p class="big">Done/collected: <b>{10-running}/10</b> · Running/queued: <b>{running}</b> · Remaining p90 sum: <b>{sum(p90s):.0f} min</b> · Updated {now.isoformat()} UTC · Source: <code>docs/cpu-inference/progress/estimates.jsonl</code> ({len(rows)} rows, {len(actuals)} actuals) · Renderer: <code>scripts/render_dashboard.py</code></p>
<div class="grid">{''.join(cards)}</div>
<section><h2>Definitions</h2><table><tr><th>Wave</th><th>Meaning</th></tr>
<tr><td>1</td><td>Disjoint workstreams dispatched first (kernel freeze WS1 + bench/docs/probes); no shared hot-file edits</td></tr>
<tr><td>2-prep→impl</td><td>Prep/design phase ran in parallel; implementation unlocked only after WS1 merge froze the v3 format</td></tr>
<tr><td>2-probe</td><td>Decision/probe deliverable; final call ratified after WS1 freeze</td></tr>
<tr><td>p50 / p90</td><td>Median / pessimistic (90%) remaining minutes. p90 = p50_left × Bayes factor exp(mu+1.28·sqrt(var+s0²/(n+1)))</td></tr>
<tr><td>run time</td><td>Delegate-reported elapsed_min only — machine-off / crash-dead wall-clock never counts</td></tr>
<tr><td>tokens</td><td>Delegate-reported total_tokens, auto-scaled (k/M). In/out/cacheR split is <b>not recorded</b> per-delegate in any accessible log (delivery reports carry total_tokens only; parent-transcript usage blocks are coordinator turns) — shown as n/r, never estimated. Price: <b>actual $0.00</b> (meta/muse-ember-1.1:free is free tier); priced-equivalent at paid list rates shown as reference only. Agent type = all <code>muse-ember-1-1-free</code></td></tr>
<tr><td>done</td><td>An <code>actual</code> row exists for the workstream (lesson rows never un-done it)</td></tr></table>
<table style="margin-top:10px"><tr><th>WS</th><th>Definition</th></tr>{''.join(f'<tr><td>{w.upper()} (Wave {WAVE[w]})</td><td>{html.escape(WSDEF[w])}</td></tr>' for w in ORDER)}</table></section>
<section><h2>Token usage by agent</h2>
<p class="big">Program total: <b>{fmtk(tot_tok)} tokens</b> · <b>{tot_tools} tool uses</b> · <b>{tot_wall/60000:.0f} min wall</b> · <b>$0.00 actual</b> (free tier; ~${tot_price:.2f} priced-equivalent reference only — splits n/r, see Definitions)</p>
{tok_html}</section>
<section><h2>Actuals — how wrong were we, and why ({len(actuals)})</h2><ul>{act_html}</ul></section>
<section><h2>Shared lessons</h2><ul>{les_html}</ul>
<p>Protocol: <code>docs/cpu-inference/progress/dashboard-format.md</code>. Setbacks: <code>docs/cpu-inference/setbacks-log.md</code>.</p></section>
</body></html>"""
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"dashboard -> {args.out} ({len(page)} bytes, {len(rows)} rows, {len(actuals)} actuals, running {running}, p90sum {sum(p90s):.0f}m)")

if __name__ == "__main__":
    main()
