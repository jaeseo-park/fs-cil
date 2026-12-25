#!/usr/bin/env python
"""Step 1a -- integrity of the released artefacts on the local machine (paths: layout.py).

* SHA-256 of every checkpoints_final/<label>/model.pt vs. (a) record/checkpoints_final/<label>/model_card.json,
  (b) record/checkpoints_final/index.json, (c) the 16-hex prefix printed in record/REPORT.md section 8.
* SHA-256 of rerun/eval_frozen.py vs. record/eval_frozen.py, record/logs/eval_frozen.sha256, rerun/eval_frozen.sha256
  and the value stored in every record/runs/*/eval.json.
* SHA-256 of the held-out data files in rerun/data/ vs. the data_sha256 stored in every record/runs/*/eval.json.
export_final.py computed weights_sha256 from the exported file itself, so a match shows that a file is the released one.
That it holds the evaluated weights of its source run is shown by re-evaluating it (compare_eval.py).
Writes local_4060ti/results/integrity.json.  Read-only with respect to everything it checks.
"""
import hashlib, json, os, re, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout import CKPT, DATA, RECORD, RERUN, RES

OUT = os.path.join(RES, "integrity.json")


def sha256(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    res = {"checkpoints": [], "eval_frozen": {}, "data": {}}
    # ---- record/REPORT.md section 8 prefixes and the export cards
    rep = open(os.path.join(RECORD, "REPORT.md"), encoding="utf-8").read()
    rep_prefix = dict(re.findall(r"\| `checkpoints_final/([^/]+)/` \|.*\| `([0-9a-f]{16})` \|", rep))
    cards = os.path.join(RECORD, "checkpoints_final")
    index = {e["label"]: e for e in json.load(open(os.path.join(cards, "index.json"), encoding="utf-8"))}
    ok_all = True
    for label in sorted(index):
        p = os.path.join(CKPT, label, "model.pt")
        if not os.path.isfile(p):
            print(f"{label:22s} weights missing: checkpoints_final/{label}/model.pt")
            res["checkpoints"].append({"label": label, "missing": True, "ok": False})
            ok_all = False
            continue
        card = json.load(open(os.path.join(cards, label, "model_card.json"), encoding="utf-8"))
        got = sha256(p)
        row = {"label": label, "bytes": os.path.getsize(p), "sha256": got,
               "model_card": card["weights_sha256"], "index_json": index[label].get("weights_sha256"),
               "report_prefix": rep_prefix.get(label)}
        row["match_model_card"] = got == row["model_card"]
        row["match_index_json"] = got == row["index_json"]
        row["match_report_prefix"] = row["report_prefix"] is not None and got.startswith(row["report_prefix"])
        row["ok"] = row["match_model_card"] and row["match_index_json"] and row["match_report_prefix"]
        ok_all &= row["ok"]
        res["checkpoints"].append(row)
        print(f"{label:22s} {got[:16]}  card={'OK' if row['match_model_card'] else 'MISMATCH'} "
              f"index={'OK' if row['match_index_json'] else 'MISMATCH'} report={'OK' if row['match_report_prefix'] else 'MISMATCH'}",
              flush=True)
    # ---- frozen evaluator
    ef = sha256(os.path.join(RERUN, "eval_frozen.py"))
    rec = sha256(os.path.join(RECORD, "eval_frozen.py"))
    logged = open(os.path.join(RECORD, "logs", "eval_frozen.sha256")).read().split()[0]
    rerun_file = open(os.path.join(RERUN, "eval_frozen.sha256")).read().split()[0]
    run_shas, run_data = set(), {}
    n_runs = 0
    for r in sorted(os.listdir(os.path.join(RECORD, "runs"))):
        f = os.path.join(RECORD, "runs", r, "eval.json")
        if not os.path.isfile(f):
            continue
        n_runs += 1
        j = json.load(open(f, encoding="utf-8"))
        run_shas.add(j.get("eval_frozen_sha256"))
        for k, v in j.get("data_sha256", {}).items():
            run_data.setdefault(k, set()).add(v)
    res["eval_frozen"] = {"sha256_now": ef, "record_copy": rec, "logged": logged, "rerun_sha256_file": rerun_file,
                          "in_report": ef in rep, "distinct_in_runs": sorted(run_shas), "n_runs": n_runs,
                          "ok": ef == rec == logged == rerun_file and run_shas == {ef} and ef in rep}
    print(f"rerun/eval_frozen.py {ef}  record copy={'OK' if ef == rec else 'MISMATCH'} logged={'OK' if ef == logged else 'MISMATCH'} "
          f"rerun sha file={'OK' if ef == rerun_file else 'MISMATCH'} runs({n_runs})={'OK' if run_shas == {ef} else run_shas} "
          f"report={'OK' if ef in rep else 'MISSING'}")
    # ---- held-out data
    for k, vals in sorted(run_data.items()):
        p = os.path.join(DATA, k)
        got = sha256(p) if os.path.isfile(p) else "missing"
        res["data"][k] = {"sha256": got, "values_in_runs": sorted(vals), "ok": vals == {got}}
        print(f"rerun/data/{k:22s} {got[:16]}  {'OK' if vals == {got} else 'MISMATCH ' + str(vals)}")
    res["all_ok"] = bool(ok_all and res["eval_frozen"]["ok"] and all(v["ok"] for v in res["data"].values()))
    res["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8", newline="\n"), indent=1)
    print(f"ALL OK: {res['all_ok']}  ({res['seconds']:.0f}s) -> local_4060ti/results/integrity.json")
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
