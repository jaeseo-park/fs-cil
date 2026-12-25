#!/usr/bin/env python
"""Step 3A -- run the original offload_bench.py on this machine (naive engine: Python loop, synchronous host->device
copies on a miss, MoE part only, trace replay of 4 x 512 held-out cross-stream tokens).
It runs rerun/offload_bench.py, which is record/offload_bench.py with one change: the transfer field is named
MiB_per_token instead of MB_per_token (the value was always MiB). results/offload_bench_A.jsonl was produced with the
original file and therefore holds MB_per_token; make_bench_tables.py reads both names.
Each (model, ratio) is run --repeats times as a separate process; the JSON line printed by offload_bench.py is stored.
Writes local_4060ti/results/offload_bench_A.jsonl (or --out)."""
import argparse, json, os, subprocess, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout import RERUN, RES

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="baseline_350m_s0,fscil_350m_s0,baseline_350m_s1,fscil_350m_s1,baseline_350m_s2,fscil_350m_s2")
ap.add_argument("--ratios", default="0.2,0.25")
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--out", default=os.path.join(RES, "offload_bench_A.jsonl"))
a = ap.parse_args()
with open(a.out, "w", encoding="utf-8", newline="\n") as f:
    for rep in range(a.repeats):
        for r in a.ratios.split(","):
            for m in a.models.split(","):
                ck = "/".join(("..", "checkpoints_final", m, "model.pt"))          # relative to rerun/
                t0 = time.time()
                p = subprocess.run([sys.executable, "-B", "offload_bench.py", "--ckpt", ck, "--ratio", r, "--seqs", "4",
                                    "--tokens", "512"], cwd=RERUN, capture_output=True, text=True)
                line = [l for l in p.stdout.splitlines() if l.startswith("{")]
                if p.returncode != 0 or not line:
                    print("FAILED", m, r, p.stderr[-2000:], flush=True)
                    sys.exit(1)
                d = json.loads(line[-1]); d["model"] = m; d["repeat"] = rep; d["wall_s"] = time.time() - t0
                f.write(json.dumps(d) + "\n"); f.flush()
                mib = d.get("MiB_per_token", d.get("MB_per_token"))
                print(f"rep{rep} {m:18s} r={r}: {d['ms_per_token_moe']:.3f} ms/tok  loads/tok {d['expert_loads_per_token']:.2f}  "
                      f"MiB/tok {mib:.2f}  ({d['wall_s']:.0f}s)", flush=True)
print("->", a.out)
