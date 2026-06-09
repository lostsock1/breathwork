#!/usr/bin/env python3
"""
Measure exact token consumption across models on the Alibaba token-plan
($30 USD) endpoint.

The token-plan billing converts each model's raw tokens into a unified
"plan-token" pool via per-model multipliers. This script:

  1. Calls every selected text model with the same prompt.
  2. Reads the API's reported usage (prompt/completion/total tokens) — this
     is ground truth, no estimation.
  3. Records latency.
  4. Optionally applies a JSON file of plan-token multipliers and projects
     how many runs the $30 pool buys per model.

Multipliers are not hardcoded because Alibaba publishes them per plan and
they change. Look them up in your token-plan dashboard, drop them in a
file, and pass --multipliers. Without it you still get raw tokens for
direct comparison.

Usage:
    python alibaba_token_cost_test.py --api-key sk-xxxx
    python alibaba_token_cost_test.py --api-key sk-xxxx \\
        --models qwen3.7-plus deepseek-v4-pro \\
        --multipliers multipliers.json \\
        --json-out results.json

multipliers.json format:
    {
      "qwen3.7-plus":    {"input": 1.0, "output": 4.0},
      "deepseek-v4-pro": {"input": 1.0, "output": 3.0}
    }
  (plan-tokens consumed per 1 raw token, separately for input vs output)
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict, field
from typing import Optional
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError

BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
BUDGET_USD = 30.0

TEXT_MODELS = [
    "qwen3.7-plus",
    "qwen3.7-max",
    "qwen3.6-plus",
    "qwen3.6-flash",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "deepseek-v3.2",
    "glm-5.1",
    "glm-5",
    "MiniMax-M2.5",
    "kimi-k2.6",
    "kimi-k2.5",
]

STANDARD_PROMPT = (
    "Write a Python function `find_duplicates(nums: list[int]) -> list[int]` "
    "that returns the values appearing more than once in `nums`, in the order "
    "their second occurrence is seen. Use O(n) time with a hash set. Include "
    "type hints, a one-line docstring with an example, and a small "
    "`if __name__ == \"__main__\":` block exercising three cases. Output the "
    "code only — no commentary, no markdown fences."
)


@dataclass
class Result:
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    latency_s: float = 0.0
    http_status: Optional[int] = None
    error: Optional[str] = None
    output_chars: int = 0
    output_preview: str = ""


def call_model(model: str, api_key: str, prompt: str, timeout: int) -> Result:
    url = f"{BASE_URL}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    start = time.perf_counter()
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
        elapsed = time.perf_counter() - start
        data = json.loads(raw)
        usage = data.get("usage") or {}
        content = ""
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            # some providers stuff reasoning into a separate field
            if not content:
                content = (msg.get("reasoning_content") or "")
        preview = content.replace("\n", " ").strip()
        return Result(
            model=model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            latency_s=round(elapsed, 2),
            http_status=status,
            output_chars=len(content),
            output_preview=(preview[:100] + "…") if len(preview) > 100 else preview,
        )
    except HTTPError as e:
        elapsed = time.perf_counter() - start
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        return Result(
            model=model,
            latency_s=round(elapsed, 2),
            http_status=e.code,
            error=f"HTTP {e.code}: {err_body[:300]}",
        )
    except URLError as e:
        elapsed = time.perf_counter() - start
        return Result(model=model, latency_s=round(elapsed, 2), error=f"URL error: {e.reason}")
    except Exception as e:
        elapsed = time.perf_counter() - start
        return Result(model=model, latency_s=round(elapsed, 2), error=f"{type(e).__name__}: {e}")


def plan_tokens_for(r: Result, multipliers: dict) -> Optional[float]:
    if r.model not in multipliers or r.prompt_tokens is None or r.completion_tokens is None:
        return None
    m = multipliers[r.model]
    return r.prompt_tokens * m.get("input", 1.0) + r.completion_tokens * m.get("output", 1.0)


def format_table(results, multipliers, plan_pool_size):
    headers = ["Model", "Prompt", "Out", "Total", "Latency(s)", "Plan tok", "Runs / $30"]
    rows = []
    for r in results:
        if r.error:
            rows.append([r.model, "—", "—", "—", f"{r.latency_s:.2f}", "—", f"ERROR: {r.error[:40]}"])
            continue
        plan_tok = plan_tokens_for(r, multipliers) if multipliers else None
        runs = ""
        if plan_tok is not None and plan_pool_size:
            runs = f"{plan_pool_size / plan_tok:,.0f}" if plan_tok > 0 else "∞"
        rows.append([
            r.model,
            str(r.prompt_tokens if r.prompt_tokens is not None else "—"),
            str(r.completion_tokens if r.completion_tokens is not None else "—"),
            str(r.total_tokens if r.total_tokens is not None else "—"),
            f"{r.latency_s:.2f}",
            f"{plan_tok:,.0f}" if plan_tok is not None else "—",
            runs,
        ])
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    line = lambda row: "  ".join(str(c).ljust(w) for c, w in zip(row, widths))
    out = [line(headers), line(["-" * w for w in widths])]
    out.extend(line(r) for r in rows)
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--api-key", required=True, help="Alibaba token-plan API key")
    parser.add_argument("--models", nargs="*", default=TEXT_MODELS,
                        help=f"Models to test. Default: all {len(TEXT_MODELS)} text models.")
    parser.add_argument("--prompt", default=STANDARD_PROMPT, help="Override the standard prompt")
    parser.add_argument("--prompt-file", help="Read prompt from a file (overrides --prompt)")
    parser.add_argument("--multipliers", help="JSON file mapping model -> {input, output} multipliers")
    parser.add_argument("--plan-pool", type=float,
                        help="Size of the $30 plan-token pool (e.g. 30000000). "
                             "Combine with --multipliers to estimate runs/$30.")
    parser.add_argument("--json-out", help="Also write raw results as JSON to this file")
    parser.add_argument("--timeout", type=int, default=180, help="Per-request timeout in seconds (default 180)")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat each model N times and average (default 1)")
    args = parser.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r") as f:
            prompt = f.read()

    multipliers = None
    if args.multipliers:
        with open(args.multipliers, "r") as f:
            multipliers = json.load(f)

    print(f"Endpoint:    {BASE_URL}")
    print(f"Prompt:      {len(prompt)} chars")
    print(f"Models:      {len(args.models)} ({args.repeat}x each)")
    if multipliers:
        print(f"Multipliers: loaded {len(multipliers)} entries from {args.multipliers}")
    if args.plan_pool:
        print(f"Plan pool:   {args.plan_pool:,.0f} plan-tokens for ${BUDGET_USD}")
    print()

    all_results = []
    for i, model in enumerate(args.models, 1):
        run_results = []
        for run in range(args.repeat):
            label = f"[{i}/{len(args.models)}] {model}"
            if args.repeat > 1:
                label += f" run {run+1}/{args.repeat}"
            print(f"{label} ... ", end="", flush=True)
            r = call_model(model, args.api_key, prompt, timeout=args.timeout)
            if r.error:
                print(f"ERROR in {r.latency_s}s — {r.error[:120]}")
            else:
                print(f"ok in {r.latency_s}s — {r.total_tokens} tok "
                      f"({r.prompt_tokens} in / {r.completion_tokens} out)")
            run_results.append(r)

        if args.repeat == 1:
            all_results.append(run_results[0])
        else:
            ok = [r for r in run_results if r.error is None]
            if not ok:
                all_results.append(run_results[0])
            else:
                avg = Result(
                    model=model,
                    prompt_tokens=round(sum(r.prompt_tokens for r in ok) / len(ok)),
                    completion_tokens=round(sum(r.completion_tokens for r in ok) / len(ok)),
                    total_tokens=round(sum(r.total_tokens for r in ok) / len(ok)),
                    latency_s=round(sum(r.latency_s for r in ok) / len(ok), 2),
                    http_status=200,
                    output_chars=round(sum(r.output_chars for r in ok) / len(ok)),
                    output_preview=ok[0].output_preview,
                )
                all_results.append(avg)

    print("\n" + format_table(all_results, multipliers, args.plan_pool))

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump([asdict(r) for r in all_results], f, indent=2)
        print(f"\nWrote {args.json_out}")

    ok = [r for r in all_results if r.error is None and r.total_tokens]
    if ok:
        print(f"\nSummary across {len(ok)} successful model(s):")
        print(f"  median total tokens: {sorted(r.total_tokens for r in ok)[len(ok)//2]}")
        cheapest = min(ok, key=lambda r: r.total_tokens)
        priciest = max(ok, key=lambda r: r.total_tokens)
        print(f"  fewest tokens:       {cheapest.model} ({cheapest.total_tokens})")
        print(f"  most tokens:         {priciest.model} ({priciest.total_tokens})")
        fastest = min(ok, key=lambda r: r.latency_s)
        slowest = max(ok, key=lambda r: r.latency_s)
        print(f"  fastest:             {fastest.model} ({fastest.latency_s}s)")
        print(f"  slowest:             {slowest.model} ({slowest.latency_s}s)")

        if multipliers and args.plan_pool:
            ranked = []
            for r in ok:
                pt = plan_tokens_for(r, multipliers)
                if pt:
                    ranked.append((args.plan_pool / pt, r.model))
            if ranked:
                ranked.sort(reverse=True)
                print(f"\n  Best $30 value (more runs is better):")
                for runs, m in ranked[:3]:
                    print(f"    {m:<20} ~{runs:,.0f} runs")

    failed = [r for r in all_results if r.error]
    if failed:
        print(f"\n{len(failed)} model(s) failed:")
        for r in failed:
            print(f"  {r.model}: {r.error[:200]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
