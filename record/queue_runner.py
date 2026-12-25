#!/usr/bin/env python
# Sequential GPU job queue: runs lines of queue.txt (one shell command per line) in order.
# A line is claimed by appending its index to queue_done.txt before running. Lines starting with '#' are skipped.
import os, subprocess, time, sys
HERE = os.path.dirname(os.path.abspath(__file__))
Q = os.path.join(HERE, "queue.txt"); D = os.path.join(HERE, "queue_done.txt")
while True:
    lines = open(Q).read().splitlines() if os.path.exists(Q) else []
    done = set(open(D).read().split()) if os.path.exists(D) else set()
    todo = [(i, l) for i, l in enumerate(lines) if l.strip() and not l.startswith("#") and str(i) not in done]
    if not todo:
        if os.path.exists(os.path.join(HERE, "queue_stop")):
            break
        time.sleep(10); continue
    # wait until no other training job is running on the GPU
    while subprocess.run("pgrep -f '[p]ython train.py'", shell=True, capture_output=True).stdout.strip():
        time.sleep(5)
    i, cmd = todo[0]
    with open(D, "a") as f:
        f.write(f"{i}\n")
    t = time.time()
    print(f"[queue] START {i}: {cmd}", flush=True)
    subprocess.run(cmd, shell=True, cwd=HERE)
    print(f"[queue] END {i} ({time.time()-t:.0f}s)", flush=True)
