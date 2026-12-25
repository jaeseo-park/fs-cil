#!/usr/bin/env python
"""Write a bf16 copy of a released fp32 checkpoint (same {"config","state_dict","meta"} format, same keys), so that the
UNMODIFIED eval_frozen.py can be run on the deployment precision.  Every floating tensor is cast with
Tensor.to(torch.bfloat16) (round-to-nearest-even) -- the same cast that eval_frozen's bf16 autocast applies to the
attention / expert / LM-head weights at run time, so only the embedding rows, the RMSNorm gains and the (fp32-computed)
router weights actually change value.
Usage: python local_4060ti/convert_bf16.py SRC.pt DST.pt
"""
import hashlib, os, sys
import torch


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, map_location="cpu", weights_only=True)
    sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    meta = dict(ck.get("meta", {}))
    meta["bf16_converted_from"] = {"file": os.path.relpath(src).replace("\\", "/"), "sha256": sha256(src)}
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save({"config": ck["config"], "state_dict": sd, "meta": meta}, dst)
    n = sum(v.numel() for v in sd.values())
    print(f"{src} -> {dst}: {len(sd)} tensors, {n/1e6:.1f} M params, {os.path.getsize(dst)/2**20:.0f} MiB, sha256 {sha256(dst)[:16]}")


if __name__ == "__main__":
    main()
