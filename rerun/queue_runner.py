"""Single-worker Linux queue for trusted local shell commands, one line per job.

Append commands to queue.txt. Exit on a failed command, with no success entry.
Restart after inspecting the failed job. Edit its line to use a fresh run name.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def event(events, key, status, **extra):
    row = dict(line=key[0], command_sha256=key[1], status=status,
               unix_time=time.time(), **extra)
    with events.open("a", encoding="utf-8") as log:
        print(json.dumps(row), file=log, flush=True)


def process_next(directory):
    root = Path(directory)
    queue = root / "queue.txt"
    events = root / "queue_events.jsonl"
    succeeded = set()
    if events.exists():
        for line in events.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["status"] == "succeeded":
                succeeded.add((row["line"], row["command_sha256"]))
    for i, raw in enumerate(queue.read_text(encoding="utf-8").splitlines()):
        command = raw.strip()
        if not command or command.startswith("#"):
            continue
        key = (i, hashlib.sha256(command.encode()).hexdigest())
        if key in succeeded:
            continue
        event(events, key, "started")
        print(f"[queue] START {i}", flush=True)
        try:
            # pipefail keeps a failed training command visible through a pipe to tee.
            subprocess.run(["bash", "-o", "pipefail", "-c", command],
                           cwd=root, check=True)
        except BaseException as exc:
            event(events, key, "failed", returncode=getattr(exc, "returncode", None),
                  error=type(exc).__name__)
            raise
        event(events, key, "succeeded", returncode=0)
        print(f"[queue] SUCCESS {i}", flush=True)
        return True
    return False


def main():
    import fcntl
    root = Path(__file__).resolve().parent
    if not (root / "queue.txt").is_file():
        sys.exit("Create rerun/queue.txt with trusted commands first.")
    (root / "logs").mkdir(exist_ok=True)
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (root / "queue_stop").exists():
            if not process_next(root):
                time.sleep(5)


if __name__ == "__main__":
    main()
