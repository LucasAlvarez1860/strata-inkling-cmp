#!/usr/bin/env python3
"""Reproducible benchmark for strata-inkling-cmp on NVIDIA CMP 30HX.

Includes warmup, multiple repetitions, median & stdev, and full hardware/software
metadata (GPU, PCIe Gen/width, driver, CUDA, git commit, temperature, clocks, power).
"""
import argparse, csv, json, random, statistics, subprocess, time, urllib.request


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.stdout.strip()


def collect_metadata():
    return {
        "gpu": sh("nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader"),
        "git_commit": sh("git rev-parse --short HEAD"),
        "cuda": sh("nvcc --version 2>/dev/null | tail -n 1 || echo unknown"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_prompt(url, model, reps, max_tokens=128, timeout=600):
    nonce = random.randint(10**8, 10**9)
    text = f"[run {nonce}] " + ("The quick brown fox jumps over the lazy dog. " * reps) + "\nSummarize the above in 128 words."
    payload = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    t = d.get("timings", {})
    return t.get("prompt_n", 0), t.get("prompt_per_second", 0.0), t.get("predicted_per_second", 0.0), round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123/v1")
    ap.add_argument("--model", default="Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_XS")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--csv", default="benchmarks/results_cmp30hx.csv")
    ap.add_argument("--md", default="benchmarks/REPORT_CMP30HX.md")
    args = ap.parse_args()

    meta = collect_metadata()
    print("META:", meta, flush=True)

    # Warmup
    run_prompt(args.url, args.model, 20, max_tokens=16)

    rows = []
    for label, reps in [("2K", 200), ("8K", 750)]:
        pps, decs, walls, pn = [], [], [], 0
        for i in range(args.runs):
            pn, pp, dec, wall = run_prompt(args.url, args.model, reps)
            pps.append(pp); decs.append(dec); walls.append(wall)
            print(f"{label} run {i+1}/{args.runs}: prompt_n={pn} PP={pp} tok/s Decode={dec} tok/s wall={wall}s", flush=True)
        row = {
            "label": label,
            "prompt_tokens": pn,
            "runs": args.runs,
            "pp_median": round(statistics.median(pps), 2),
            "pp_stdev": round(statistics.stdev(pps), 2) if len(pps) > 1 else 0.0,
            "decode_median": round(statistics.median(decs), 2),
            "decode_stdev": round(statistics.stdev(decs), 2) if len(decs) > 1 else 0.0,
            "wall_median_s": round(statistics.median(walls), 2),
            "git_commit": meta["git_commit"],
            "gpu_meta": meta["gpu"],
        }
        rows.append(row)

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(args.md, "w") as f:
        f.write(f"# CMP 30HX Benchmark Report (`{meta['git_commit']}`)\n\n")
        f.write(f"- **GPU / PCIe / Driver / Temp:** `{meta['gpu']}`\n")
        f.write(f"- **Timestamp:** `{meta['timestamp']}`\n\n")
        f.write("| Prompt | Tokens | Runs | PP Median ± σ (tok/s) | Decode Median ± σ (tok/s) | Wall (s) |\n")
        f.write("| --- | --- | --- | --- | --- | --- |\n")
        for r in rows:
            f.write(f"| {r['label']} | {r['prompt_tokens']} | {r['runs']} | {r['pp_median']} ± {r['pp_stdev']} | {r['decode_median']} ± {r['decode_stdev']} | {r['wall_median_s']} |\n")


if __name__ == "__main__":
    main()
