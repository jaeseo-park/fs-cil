"""Read-only checks on historical results. No model or GPU needed."""
import io
import re
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audit_moe as audit


class Record(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = audit.read_bundle(None)
        with redirect_stdout(io.StringIO()):
            cls.runs = audit.verify(cls.files)

    def test_frozen_evaluators_match(self):
        self.assertEqual(self.files['eval_frozen.py'], (ROOT/'rerun/eval_frozen.py').read_bytes())

    def test_summary(self):
        for base, method, expected in [
            (audit.S, audit.F, ('+0.379', '-52.436', '-59.668', '4/5', '+1.825%')),
            (audit.B, audit.G, ('+0.912', '-53.539', '-60.182', '1/3', '+2.113%')),
        ]:
            with redirect_stdout(io.StringIO()) as out:
                audit.compare(self.runs, base, method, 'test')
                audit.timing(self.files, base, method)
            result = out.getvalue()
            summary = next(l for l in result.splitlines() if l.startswith('mean ratio'))
            for field in expected[:-1]:
                self.assertIn(field, summary)
            self.assertEqual(result.count(expected[-1]), 2, 'raw vs corrected overhead')

    def test_reject_modified_metric(self):
        import json
        files = self.files.copy()
        key = 'runs/fs_big_s0/eval.json'
        changed = json.loads(files[key])
        changed['cross']['per_layer']['miss@20'][0] = 0
        files[key] = json.dumps(changed).encode()
        with self.assertRaisesRegex(ValueError, 'miss'):
            audit.verify(files)

    def test_queued_without_evaluation(self):
        hist = (ROOT/'record/logs/queue_runner.log').read_text()
        jobs = re.findall(r'^\[queue\] START (\d+): .*?--name (\S+)', hist, re.M)
        missing = {name for i, name in jobs if name not in self.runs and f'[queue] END {i} (' in hist}
        self.assertEqual(missing, {'cil_h_b01_c_doc','f1_b3_L17_lb0','f1_b1_L17_lb0_cap1',
                                   'fs_det_b2_s1','hinge_big_s0'})
