#!/usr/bin/env python3
"""FastMCP server: lightweight Hugging Face model analysis.

Replaces ad-hoc `python3 - <<EOF` snippets that fetch config/tokenizer files
from HF and print selected fields. Tools here return structured JSON so an
agent can use the values directly (architecture fields, special-token ids,
EOS ids) without shell heredocs.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("hf-analysis")

HF_BASE = "https://huggingface.co"
CONFIG_FIELDS = [
    "architectures",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "rms_norm_eps",
    "rope_theta",
    "tie_word_embeddings",
    "max_position_embeddings",
]
SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<|begin_of_text|>",
    "<|eot_id|>",
]


def _get_json(url: str, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "hf-analysis-mcp/0.1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


FINDINGS_PATH = Path(__file__).resolve().parents[2] / "docs" / "cpu-inference" / "data" / "hf-analysis-findings.jsonl"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _persist(tool: str, repo: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Append a dated finding row; MCP findings must survive chat compaction."""
    row = {
        "timestamp": _now_iso(),
        "tool": tool,
        "repo": repo,
        "findings": payload,
    }
    try:
        FINDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FINDINGS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception as e:  # persistence must never break the tool result
        payload["_persist_error"] = f"{type(e).__name__}: {e}"
    payload["_findings_path"] = str(FINDINGS_PATH)
    payload["_timestamp"] = row["timestamp"]
    return payload


def _fetch(repo: str, filename: str) -> dict[str, Any]:
    """Fetch `filename` from `repo`@main; return {} with an _error key on failure."""
    repo = repo.strip().rstrip("/")
    if not repo:
        return {"_error": "empty repo id"}
    url = f"{HF_BASE}/{repo}/raw/main/{filename}"
    try:
        data = _get_json(url)
        if isinstance(data, dict):
            return data
        return {"_error": f"{filename} is not a JSON object"}
    except urllib.error.HTTPError as e:
        return {"_error": f"HTTP {e.code} fetching {url}"}
    except Exception as e:  # network, timeout, decode
        return {"_error": f"{type(e).__name__}: {e}"}


@mcp.tool()
def analyze_model(repo: str) -> dict[str, Any]:
    """Analyze one HF model repo: architecture config + tokenizer specials + EOS.

    Equivalent to the ad-hoc snippet:
      - prints config fields (hidden/intermediate/layers/heads/head_dim/vocab/
        rms_eps/rope_theta/tie/max_seq)
      - resolves special-token ids from tokenizer_config.json added_tokens_decoder
      - reports eos/bos from tokenizer_config and generation_config eos_token_id

    Args:
        repo: Hugging Face repo id, e.g. "HuggingFaceTB/SmolLM2-360M-Instruct"
              or "Qwen/Qwen2.5-0.5B-Instruct".
    Returns structured JSON; per-file failures appear under "_errors".
    """
    repo = repo.strip()
    errors: dict[str, str] = {}

    cfg_raw = _fetch(repo, "config.json")
    if "_error" in cfg_raw:
        errors["config.json"] = cfg_raw["_error"]
        cfg: dict[str, Any] = {}
    else:
        cfg = {k: cfg_raw.get(k) for k in CONFIG_FIELDS}

    tok_raw = _fetch(repo, "tokenizer_config.json")
    specials: dict[str, Any] = {}
    eos_token = bos_token = None
    if "_error" in tok_raw:
        errors["tokenizer_config.json"] = tok_raw["_error"]
    else:
        eos_token = tok_raw.get("eos_token")
        bos_token = tok_raw.get("bos_token")
        decoder = tok_raw.get("added_tokens_decoder", {}) or {}
        inv = {}
        for k, v in decoder.items():
            if isinstance(v, dict) and "content" in v:
                try:
                    inv[v["content"]] = int(k)
                except (TypeError, ValueError):
                    continue
        specials = {s: inv.get(s) for s in SPECIAL_TOKENS}

    gen_raw = _fetch(repo, "generation_config.json")
    gen_eos = None
    if "_error" in gen_raw:
        errors["generation_config.json"] = gen_raw["_error"]
    else:
        gen_eos = gen_raw.get("eos_token_id")

    result: dict[str, Any] = {
        "repo": repo,
        "config": cfg,
        "special_tokens": specials,
        "eos_token": eos_token,
        "bos_token": bos_token,
        "generation_eos_token_id": gen_eos,
    }
    if errors:
        result["_errors"] = errors
    return _persist("analyze_model", repo, result)


@mcp.tool()
def analyze_models(repos: list[str]) -> dict[str, Any]:
    """Analyze several repos at once; returns {repo: analysis} plus a summary table."""
    analyses = {r: analyze_model(r) for r in repos}
    comparison = []
    for repo, a in analyses.items():
        c = a.get("config", {})
        comparison.append(
            {
                "repo": repo,
                "architectures": c.get("architectures"),
                "hidden_size": c.get("hidden_size"),
                "intermediate_size": c.get("intermediate_size"),
                "n_layers": c.get("num_hidden_layers"),
                "n_heads": c.get("num_attention_heads"),
                "n_kv_heads": c.get("num_key_value_heads"),
                "head_dim": c.get("head_dim"),
                "vocab_size": c.get("vocab_size"),
                "tie_word_embeddings": c.get("tie_word_embeddings"),
                "im_start": a.get("special_tokens", {}).get("<|im_start|>"),
                "im_end": a.get("special_tokens", {}).get("<|im_end|>"),
                "eos_token": a.get("eos_token"),
                "generation_eos": a.get("generation_eos_token_id"),
            }
        )
    return _persist("analyze_models", ",".join(repos), {"analyses": analyses, "comparison": comparison})


@mcp.tool()
def llmasm_compatibility(repo: str) -> dict[str, Any]:
    """Assess whether a model could plausibly run in this repo's `llmasm` engine.

    llmasm constraints (from shared/transformer.asm + scripts/export_weights.py):
      - plain Llama-style dense decoder: q/k/v/o proj, gate/up/down, input_layernorm,
        post_attention_layernorm, final norm; tied embed==lm_head checked when tied
      - QK-norm tensors (q_norm/k_norm) are REQUIRED by the current exporter
      - head_dim must be a nonzero multiple of 32, <= Q8_MAX_K (16384);
        dim/hidden/q_dim likewise; K multiple of 32
      - tokenizer: GPT-2-style BPE (byte_to_tok + merges hash table) from tokenizer.json
      - chat prefix hardcodes Qwen3 <|im_start|>/<|im_end|>/<think> ids (151645/151643...)

    This tool does NOT verify tensor names or run the model; it flags shape-level
    blockers from config.json so you know what code would need to change.
    """
    a = analyze_model(repo)
    cfg = a.get("config", {})
    arch = cfg.get("architectures") or []
    blockers: list[str] = []
    warnings: list[str] = []

    def _le32_ok(name: str, v: Any) -> None:
        if v is None:
            blockers.append(f"{name} missing from config.json")
        elif not isinstance(v, int) or v <= 0 or v % 32 != 0 or v > 16384:
            blockers.append(f"{name}={v} violates llmasm rule: nonzero multiple of 32, <=16384")

    _le32_ok("hidden_size", cfg.get("hidden_size"))
    _le32_ok("intermediate_size", cfg.get("intermediate_size"))

    n_heads, n_kv, hd = cfg.get("num_attention_heads"), cfg.get("num_key_value_heads"), cfg.get("head_dim")
    if hd is None and isinstance(n_heads, int) and isinstance(cfg.get("hidden_size"), int) and n_heads > 0:
        # Llama-family configs often omit head_dim; HF transformers derive it.
        if cfg["hidden_size"] % n_heads == 0:
            hd = cfg["hidden_size"] // n_heads
            warnings.append(f"head_dim derived as hidden_size/num_attention_heads = {hd} (absent from config.json)")
    _le32_ok("head_dim", hd)
    if isinstance(n_heads, int) and isinstance(n_kv, int) and isinstance(hd, int) and n_kv > 0:
        if n_heads % n_kv != 0:
            blockers.append(f"num_attention_heads={n_heads} is not a multiple of num_key_value_heads={n_kv} (llmasm GQA check)")
        q_dim = n_heads * hd
        if q_dim > 16384:
            blockers.append(f"q_dim={q_dim} exceeds Q8_MAX_K=16384")
    else:
        blockers.append("attention head counts missing; cannot validate GQA/q_dim")

    arch_str = ",".join(arch) if arch else ""
    if any(x in arch_str for x in ("Lfm", "Gemma", "Qwen3Moe", "Qwen3_5", "Qwen4")):
        blockers.append(f"architecture {arch!r} is not plain dense Llama-style; llmasm has no branch for it")
    if "Qwen2ForCausalLM" in arch_str or "LlamaForCausalLM" in arch_str:
        warnings.append(
            "Qwen2/Llama architecture: no q_norm/k_norm tensors. Current exporter "
            "requires them (scripts/export_weights.py lines 279-280); llmasm would "
            "need a no-QK-norm layout branch (layer stride shrinks by 2*head_dim*4)."
        )
    if cfg.get("tie_word_embeddings") is False:
        warnings.append(
            "tie_word_embeddings=false: exporter's tied-embed assertion is skipped, "
            "but you must confirm the loader's lm_head pointer path is exercised; "
            "current .asmbin layout assumes tied embeddings (HDR_FLAG_TIED_EMB)."
        )

    specials = a.get("special_tokens", {})
    if specials.get("<|im_start|>") is None or specials.get("<|im_end|>") is None:
        warnings.append(
            "No <|im_start|>/<|im_end|> added tokens: llmasm's tok_build_chat_prompt "
            "hardcodes Qwen3 ids 151644/151645/151643/151667/151668. Raw mode "
            "(--raw) avoids the chat template; chat mode needs per-model specials."
        )

    verdict = "blocked" if blockers else ("needs_code" if warnings else "shapes_ok")
    return _persist("llmasm_compatibility", repo, {
        "repo": repo,
        "architectures": arch,
        "verdict": verdict,
        "blockers": blockers,
        "warnings": warnings,
        "config": cfg,
        "special_tokens": specials,
        "eos_token": a.get("eos_token"),
        "generation_eos_token_id": a.get("generation_eos_token_id"),
        "_errors": a.get("_errors", {}),
    })


@mcp.tool()
def list_special_tokens(repo: str) -> dict[str, Any]:
    """Just the special-token id map + eos/bos for a repo (fast path)."""
    a = analyze_model(repo)
    return _persist("list_special_tokens", repo, {
        "repo": repo,
        "special_tokens": a.get("special_tokens", {}),
        "eos_token": a.get("eos_token"),
        "bos_token": a.get("bos_token"),
        "generation_eos_token_id": a.get("generation_eos_token_id"),
        "_errors": a.get("_errors", {}),
    })


@mcp.tool()
def recent_findings(limit: int = 20, repo_contains: str = "") -> dict[str, Any]:
    """Read the newest dated findings from the persistent JSONL log.

    Args:
        limit: max rows to return (most recent first).
        repo_contains: optional substring filter on the repo field.
    """
    rows: list[dict[str, Any]] = []
    if FINDINGS_PATH.exists():
        for line in FINDINGS_PATH.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if repo_contains and repo_contains not in str(row.get("repo", "")):
                continue
            rows.append(row)
    rows.reverse()
    return {
        "path": str(FINDINGS_PATH),
        "count_returned": min(limit, len(rows)),
        "count_total": len(rows),
        "findings": rows[:limit],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
