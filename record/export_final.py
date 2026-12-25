#!/usr/bin/env python
"""Copies the final baseline / FS-CIL checkpoints to checkpoints_final/<label>/ with their eval.json, train log and a
model card (sha256 of the weights, config, parameter counts, headline metrics). Weights are the exact fp32 tensors that
eval_frozen.py measured (cast to bf16 at load time for deployment)."""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "checkpoints_final")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def export(run, label):
    src = os.path.join(HERE, "ckpt", run, "model.pt")
    if not os.path.exists(src):
        print("missing", run); return None
    d = os.path.join(OUT, label); os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, "model.pt")
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)          # hard link: no extra space, survives deletion of ckpt/
        except OSError:
            shutil.copy2(src, dst)
    ev = json.load(open(os.path.join(HERE, "runs", run, "eval.json")))
    shutil.copy2(os.path.join(HERE, "runs", run, "eval.json"), os.path.join(d, "eval.json"))
    shutil.copy2(os.path.join(HERE, "runs", run, "train_log.txt"), os.path.join(d, "train_log.txt"))
    c = ev["config"]
    E, D, H, L = c["n_experts"], c["d_model"], c["d_expert"], c["n_layers"]
    card = {"label": label, "source_run": run, "weights_sha256": sha(dst), "config": c,
            "expert_bytes_bf16": 3 * D * H * 2, "experts_total": E * L,
            "all_expert_bytes_bf16": 3 * D * H * 2 * E * L,
            "eval_frozen_sha256": ev.get("eval_frozen_sha256"),
            "prose_ppl": ev["prose"]["val_ppl"], "code_ppl": ev["code"]["val_ppl"], "cross_ppl": ev["cross"]["val_ppl"],
            "cross_miss": {k: ev["cross"][k] for k in ("miss@15", "miss@20", "miss@25", "miss@35")},
            "dead_experts": ev["dead_experts"]}
    json.dump(card, open(os.path.join(d, "model_card.json"), "w"), indent=1)
    print(label, "<-", run, card["weights_sha256"][:16])
    return card


if __name__ == "__main__":
    pairs = [a.split("=") for a in sys.argv[1:]]   # label=run
    cards = [export(r, l) for l, r in pairs]
    json.dump([c for c in cards if c], open(os.path.join(OUT, "index.json"), "w"), indent=1)
