#!/usr/bin/env python3
"""
Precision calibration for ONE Alibaba token-plan model.

Derives separate input/output plan-token multipliers by running two calls
with very different in/out ratios, then reading the pool delta after each.

Math: two calls give a 2×2 linear system
    in_a * m_in + out_a * m_out = delta_A
    in_b * m_in + out_b * m_out = delta_B

Solved exactly for m_in, m_out (plan-units per raw token, separately for
input vs output).

Flow:
  1. Tell script your current pool reading (e.g. 8404.50)
  2. Script sends Call A (tiny input, big output)
  3. You read the dashboard, type the new pool reading
  4. Script sends Call B (big input, tiny output)
  5. You read the dashboard again
  6. Script prints exact $-per-1k-tokens for input and output

Usage:
    python alibaba_calibrate_model.py --api-key sk-xxx --model deepseek-v4-pro

Tip: add --wait 15 if your dashboard is slow to refresh between calls.
"""

import argparse
import json
import sys
import time
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError

BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
POOL_SIZE = 25_000.0
BUDGET_USD = 30.0
USD_PER_UNIT = BUDGET_USD / POOL_SIZE  # 0.0012

PROMPT_A = (
    "Write a detailed 800-word essay tracing the history of programming "
    "languages from the 1950s to today. Cover at minimum: Fortran, Lisp, "
    "COBOL, Algol, C, Smalltalk, C++, Python, Java, Haskell, JavaScript, "
    "Go, Rust, and Zig. Include the year of creation and the primary "
    "design motivation for each. Write in flowing paragraphs, no bullet "
    "lists, no headers, no markdown. Begin now."
)

_FILLER_PARA = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do "
    "eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim "
    "ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut "
    "aliquip ex ea commodo consequat. Duis aute irure dolor in "
    "reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla "
    "pariatur. Excepteur sint occaecat cupidatat non proident, sunt in "
    "culpa qui officia deserunt mollit anim id est laborum."
)
PROMPT_B = (
    "Read the following text. After reading, reply with only the single "
    "word OK and nothing else. No explanation, no markdown, no quotes.\n\n"
    + (_FILLER_PARA + "\n\n") * 25
    + "Reply with only: OK"
)


def call(model: str, api_key: str, prompt: str, timeout: int = 300) -> dict:
    url = f"{BASE_URL}/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }).encode("utf-8")
    req = urlrequest.Request(url, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })
    start = time.perf_counter()
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        elapsed = time.perf_counter() - start
    except HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err[:300]}")
    except URLError as e:
        raise RuntimeError(f"URL error: {e.reason}")
    usage = data.get("usage") or {}
    msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
    content = msg.get("content") or msg.get("reasoning_content") or ""
    one_line = content.replace("\n", " ").strip()
    preview = one_line[:120] + "…" if len(one_line) > 120 else one_line
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "latency": round(elapsed, 2),
        "output_chars": len(content),
        "preview": preview,
    }


def read_pool(prompt_text: str, preset=None) -> float:
    if preset is not None:
        print(f"{prompt_text}{preset}")
        return float(preset)
    while True:
        raw = input(prompt_text).strip()
        try:
            return float(raw)
        except ValueError:
            print("  (need a number like 8404.50, try again)")


def solve(in_a, out_a, delta_a, in_b, out_b, delta_b):
    det = in_a * out_b - in_b * out_a
    if abs(det) < 1e-9:
        return None, None
    m_in = (delta_a * out_b - delta_b * out_a) / det
    m_out = (in_a * delta_b - in_b * delta_a) / det
    return m_in, m_out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--api-key", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--pool-before", type=float, help="Skip first interactive prompt")
    p.add_argument("--pool-after-a", type=float, help="Skip second interactive prompt")
    p.add_argument("--pool-after-b", type=float, help="Skip third interactive prompt")
    p.add_argument("--wait", type=int, default=0, help="Pause N seconds after each call for dashboard to refresh")
    p.add_argument("--timeout", type=int, default=300)
    args = p.parse_args()

    print(f"Model:    {args.model}")
    print(f"Endpoint: {BASE_URL}")
    print(f"Pool:     {POOL_SIZE:,.0f} units = ${BUDGET_USD}  (${USD_PER_UNIT:.6f}/unit)")
    print()

    pool_0 = read_pool("Pool usage BEFORE any calls (e.g. 8404.50): ", args.pool_before)

    print(f"\n>>> Call A — tiny input / big output")
    a = call(args.model, args.api_key, PROMPT_A, timeout=args.timeout)
    print(f"    prompt_tokens:     {a['prompt_tokens']}")
    print(f"    completion_tokens: {a['completion_tokens']}")
    print(f"    total_tokens:      {a['total_tokens']}")
    print(f"    latency:           {a['latency']}s")
    print(f"    preview:           {a['preview']}")
    if args.wait:
        print(f"    waiting {args.wait}s for dashboard refresh...")
        time.sleep(args.wait)

    pool_a = read_pool("\nPool usage AFTER call A: ", args.pool_after_a)
    delta_a = pool_a - pool_0
    print(f"    delta_A = {delta_a:.4f} plan-units  (= ${delta_a * USD_PER_UNIT:.5f})")

    print(f"\n>>> Call B — big input / tiny output")
    b = call(args.model, args.api_key, PROMPT_B, timeout=args.timeout)
    print(f"    prompt_tokens:     {b['prompt_tokens']}")
    print(f"    completion_tokens: {b['completion_tokens']}")
    print(f"    total_tokens:      {b['total_tokens']}")
    print(f"    latency:           {b['latency']}s")
    print(f"    preview:           {b['preview']}")
    if args.wait:
        print(f"    waiting {args.wait}s for dashboard refresh...")
        time.sleep(args.wait)

    pool_b = read_pool("\nPool usage AFTER call B: ", args.pool_after_b)
    delta_b = pool_b - pool_a
    print(f"    delta_B = {delta_b:.4f} plan-units  (= ${delta_b * USD_PER_UNIT:.5f})")

    m_in, m_out = solve(
        a["prompt_tokens"], a["completion_tokens"], delta_a,
        b["prompt_tokens"], b["completion_tokens"], delta_b,
    )

    print("\n" + "=" * 64)
    print(f"  RESULT — {args.model}")
    print("=" * 64)
    if m_in is None:
        print("Linear system is degenerate (the two calls had too-similar ratios).")
        sys.exit(2)

    in_per_1k_usd = m_in * USD_PER_UNIT * 1_000
    out_per_1k_usd = m_out * USD_PER_UNIT * 1_000
    in_per_1m_usd = in_per_1k_usd * 1_000
    out_per_1m_usd = out_per_1k_usd * 1_000

    print(f"  Input  multiplier : {m_in:.6f} plan-units / raw token")
    print(f"  Output multiplier : {m_out:.6f} plan-units / raw token")
    print()
    print(f"  USD per 1k tokens : input ${in_per_1k_usd:.5f}   output ${out_per_1k_usd:.5f}")
    print(f"  USD per 1M tokens : input ${in_per_1m_usd:.3f}      output ${out_per_1m_usd:.3f}")
    print()
    if m_in <= 0 or m_out <= 0:
        print("  ⚠ Negative multiplier detected.")
        print("    Causes: dashboard hadn't updated yet, or model bills hidden reasoning")
        print("    tokens not in `completion_tokens`. Retry with --wait 30.")
    else:
        print(f"  Cost formula:")
        print(f"    USD = ${in_per_1k_usd:.5f} × input_k_tokens"
              f"  +  ${out_per_1k_usd:.5f} × output_k_tokens")
        print()
        print(f"  Output/input ratio: {m_out / m_in:.2f}×"
              f"  (>1 = output costs more, common for reasoning models)")

    # Self-check
    pred_a = a["prompt_tokens"] * m_in + a["completion_tokens"] * m_out
    pred_b = b["prompt_tokens"] * m_in + b["completion_tokens"] * m_out
    print()
    print("  Sanity check (model predicts the deltas you reported):")
    print(f"    Call A: predicted {pred_a:.4f}  observed {delta_a:.4f}")
    print(f"    Call B: predicted {pred_b:.4f}  observed {delta_b:.4f}")

    # Hidden-reasoning hint
    a_visible_chars_per_completion_token = a["output_chars"] / max(a["completion_tokens"], 1)
    if a_visible_chars_per_completion_token > 10:
        print()
        print(f"  Note: visible output is {a_visible_chars_per_completion_token:.1f} chars per "
              f"reported completion token — possible undercounting if model has hidden reasoning.")


if __name__ == "__main__":
    main()
