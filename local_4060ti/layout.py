"""Paths of the release layout, shared by the local_4060ti scripts.

  rerun/                      code: eval_frozen.py (byte-identical to record/eval_frozen.py), eval_policy.py, model.py, ...
  rerun/data/                 held-out arrays, where rerun/eval_frozen.py reads them (not in Git: rerun/README.md)
  record/                     frozen original records: runs/*/eval.json and train logs, checkpoints_final/*/model_card.json
  checkpoints_final/<label>/  released weights model.pt (not in Git: checkpoints_final/README.md)
  local_4060ti/results/       raw results of the RTX 4060 Ti verification
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RERUN = os.path.join(ROOT, "rerun")
DATA = os.path.join(RERUN, "data")
RECORD = os.path.join(ROOT, "record")
CKPT = os.path.join(ROOT, "checkpoints_final")
RES = os.path.join(HERE, "results")
