#!/usr/bin/env python3
"""Reproducible benchmark for strata-inkling-cmp on NVIDIA CMP 30HX."""
import argparse, csv, json, random, subprocess, time, urllib.request

def run_prompt(url, model, reps, max_tokens=128):
    nonce = random.randint(10**8, 10**9)
    text = f"[run {nonce}] " + ("The quick brown fox jumps over the lazy dog. " * reps) + "\nSummarize the above in 128 words."
    payload = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{url.rstrip("/")}/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_per_second", 0.0), t.get("predicted_per_second", 0.0), round(time.time() - t0, 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123/v1")
    ap.add_argument("--model", default="Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_XS")
    ap.add_argument("--csv", default="benchmarks/results_cmp30hx.csv")
    args = ap.parse_args()
    rows = []
    for label, reps in [("2K", 200), ("8K", 750), ("32K", 3000)]:
        pn, pp, dec, wall = run_prompt(args.url, args.model, reps)
        print(f"{label}: prompt_n={pn} PP={pp} tok/s Decode={dec} tok/s wall={wall}s", flush=True)
        rows.append({"label": label, "prompt_tokens": pn, "pp_tok_s": pp, "decode_tok_s": dec, "wall_s": wall})
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "prompt_tokens", "pp_tok_s", "decode_tok_s", "wall_s"])
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
