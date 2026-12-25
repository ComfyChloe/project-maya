#!/usr/bin/env python3
"""A small OpenAI-compatible benchmark for a running Maya: prefill and decode tokens/s read from the response's
`timings` (Maya adds them).  Warm-up first (the first request after a load compiles kernels on SYCL), then a short,
a ~270-token and a ~1,700-token prompt.

    python tools/qwen4/bench_openai_timings.py [--base http://127.0.0.1:18443] [--model qwen4-35b-a3b] [--out file]

A second run on the same model shows steady state: repeated long prompts hit the prompt cache (prompt_n drops to 1),
so use the first run's `long` result for the prefill figure and the repeat for decode."""
import argparse
import json
import time
import urllib.request

FILL = ("The quick brown fox jumps over the lazy dog while the stars wheel slowly above the quiet valley, and the "
        "river keeps its patient course toward the distant sea. ")


def ask(base, model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read().decode())
    wall = time.time() - t0
    t = d.get("timings") or {}
    pn = t.get("prompt_n") or (d.get("usage") or {}).get("prompt_tokens") or 0
    pm = t.get("prompt_ms") or 0
    dn = t.get("predicted_n") or (d.get("usage") or {}).get("completion_tokens") or 0
    dm = t.get("predicted_ms") or 0
    return {"prompt_n": pn, "prompt_ms": round(pm, 1),
            "prefill_tok_s": round(t.get("prompt_per_second") or (pn / (pm / 1000) if pm else 0), 1),
            "predicted_n": dn, "predicted_ms": round(dm, 1),
            "decode_tok_s": round(t.get("predicted_per_second") or (dn / (dm / 1000) if dm else 0), 1),
            "wall_s": round(wall, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18443")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cases = [("short", "Say hello in one short sentence.", 64),
             ("mid", FILL * 8 + "\n\nSummarise the passage above in one sentence.", 64),
             ("long", FILL * 55 + "\n\nSummarise the passage above in one sentence.", 32)]
    warm = ask(a.base, a.model, "Hello.", 8)
    print("warm-up:", warm, flush=True)
    out = {"model": a.model, "warmup": warm, "cases": {}}
    for name, prompt, n in cases:
        out["cases"][name] = ask(a.base, a.model, prompt, n)
        print(name, out["cases"][name], flush=True)
    if a.out:
        json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
        print("written", a.out)


if __name__ == "__main__":
    main()
