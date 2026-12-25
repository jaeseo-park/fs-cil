"""Regression tests for bookkeeping without training. Temp files only."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'rerun'))
from queue_runner import process_next
from run_support import evaluate, interval_tps, sha256, verify_evaluator


class Timing(unittest.TestCase):
    def test_first_full_partial_intervals(self):
        b = 65536
        self.assertEqual(interval_tps(b, 0, 1), b)
        self.assertEqual(interval_tps(51*b, b, 2), 25*b)
        self.assertEqual(interval_tps(1831*b, 1801*b, 2), 15*b)
        self.assertEqual(interval_tps(3662*b, 3651*b, 2), 5.5*b)

    def test_frozen_hash(self):
        self.assertEqual(verify_evaluator(ROOT/'rerun'), sha256(ROOT/'record/eval_frozen.py'))


class Job(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.dst = self.root/'run'/'eval.json'
        self.dst.parent.mkdir()
        self.ckpt = self.root/'model.pt'

    def fake(self, body):
        f = self.root/'eval_frozen.py'
        f.write_text(body, encoding='utf-8')
        (self.root/'eval_frozen.sha256').write_text(sha256(f)+'  eval_frozen.py\n')

    def run_eval(self):
        evaluate(self.root, self.ckpt, self.dst, lambda line: None)

    def test_failed_eval_propagates_and_discards_partial_json(self):
        self.fake("import sys, pathlib\npathlib.Path(sys.argv[-1]).write_text('{}')\nsys.exit(19)")
        with self.assertRaises(subprocess.CalledProcessError) as err:
            self.run_eval()
        self.assertEqual(err.exception.returncode, 19)
        self.assertFalse(self.dst.exists())

    def test_success_without_output_rejected(self):
        self.fake('pass')
        with self.assertRaises(FileNotFoundError):
            self.run_eval()
        self.assertFalse(self.dst.exists())

    def test_mismatched_hash_rejected(self):
        self.fake('pass')
        (self.root/'eval_frozen.py').write_text('print(1)')
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.run_eval()

    def test_valid_eval_published_once(self):
        self.fake("""import hashlib,json,sys,pathlib
sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
data = dict(meta=dict(args=dict(name='run')), config=dict(top_k=2), ckpt=sys.argv[2],
            eval_frozen_sha256=sha)
pathlib.Path(sys.argv[-1]).write_text(json.dumps(data))
""")
        self.run_eval()
        self.assertEqual(json.loads(self.dst.read_text())['config']['top_k'], 2)
        with self.assertRaises(FileExistsError):
            self.run_eval()

    @unittest.skipUnless(shutil.which('bash'), "Linux queue uses Bash")
    def test_queue_failure_restart_and_success(self):
        q = self.root/'queue.txt'
        q.write_text('exit 23 | cat\n')
        with contextlib.redirect_stdout(io.StringIO()):
            for attempt in range(2):
                with self.assertRaises(subprocess.CalledProcessError) as err:
                    process_next(self.root)
                self.assertEqual(err.exception.returncode, 23)
            q.write_text('true\n')
            self.assertTrue(process_next(self.root))
            self.assertFalse(process_next(self.root))
            q.write_text('echo updated > marker\n')
            self.assertTrue(process_next(self.root))
            self.assertEqual((self.root/'marker').read_text(), 'updated\n')
        events = (self.root/'queue_events.jsonl').read_text().splitlines()
        self.assertEqual([json.loads(line)['status'] for line in events],
                         ['started','failed']*2+['started','succeeded']*2)
