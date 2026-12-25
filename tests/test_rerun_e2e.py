"""End-to-end regression checks of rerun/train.py and rerun/queue_runner.py.

The 12 checks of the local RTX 4060 Ti audit, ported to this package's rerun/ design (6 for train.py, 6 for the queue).
Train: rerun/{train,model,losses,run_support}.py are copied into a temporary sandbox with a synthetic train.bin and a
stub evaluator with a matching eval_frozen.sha256, so that success and failure can be forced. rerun/eval_frozen.py is
never run or modified. Each run trains the small config for 3 steps (CUDA, about 3 GB of GPU memory, a few minutes
in total because one run uses torch.compile).
Queue: trusted shell commands run through Bash in a temporary directory.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

try:
    import torch
    CUDA = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
except ImportError:
    torch, CUDA = None, False

ROOT = Path(__file__).resolve().parents[1]
RERUN = ROOT/'rerun'
sys.path.insert(0, str(RERUN))

STUB = '''import hashlib, json, os, pathlib, sys
a = sys.argv
out, ckpt = a[a.index("--out") + 1], a[a.index("--ckpt") + 1]
rc = int(os.environ.get("STUB_EVAL_RC", "0"))
if rc:
    print("stub evaluation failure", file=sys.stderr)
    sys.exit(rc)
sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
json.dump(dict(meta=dict(args=dict(name=pathlib.Path(ckpt).parent.name)), config=dict(top_k=2), ckpt=ckpt,
               eval_frozen_sha256=sha), open(out, "w"))
print("[eval_frozen stub] ok")
'''
# The recorded FS-CIL recipe (record/runs/fs_s1/train_log.txt). With 3 steps the locality loss is active in steps 1-2.
FSCIL = ['--cache_coef', '0.1', '--cache_C', '6,8', '--cache_kind', 'freemax', '--cache_margin', '0.5',
         '--cache_free', '1', '--center', '--floor_coef', '0.05', '--floor_tau', '0.3',
         '--loc_start', '0.1', '--loc_ramp', '0.2', '--layers', '1-7']


@unittest.skipUnless(CUDA, 'Requires PyTorch and BF16-capable CUDA')
class Train(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        cls.td = tempfile.TemporaryDirectory(prefix='fscil_train_', ignore_cleanup_errors=True)
        sb = cls.sb = Path(cls.td.name)
        for f in ('train.py', 'model.py', 'losses.py', 'run_support.py'):
            shutil.copy(RERUN/f, sb)
        (sb/'eval_frozen.py').write_text(STUB, encoding='utf-8')
        sha = hashlib.sha256((sb/'eval_frozen.py').read_bytes()).hexdigest()
        (sb/'eval_frozen.sha256').write_text(sha + '  eval_frozen.py\n')
        (sb/'data').mkdir()
        np.random.default_rng(0).integers(1, 50000, size=8*1024 + 1, dtype=np.uint16).tofile(sb/'data'/'train.bin')
        base = [sys.executable, '-B', 'train.py', '--bs', '2', '--tokens', str(3*2*1024), '--warmup', '1',
                '--stat_every', '1000']

        def run(name, rc, *extra):
            env = dict(os.environ, STUB_EVAL_RC=str(rc), PYTHONIOENCODING='utf-8')
            p = subprocess.run(base + ['--name', name, *extra], cwd=sb, env=env, capture_output=True,
                               text=True, encoding='utf-8', errors='replace')
            log = sb/'runs'/name/'train_log.txt'
            return p, log.read_text(encoding='utf-8') if log.exists() else ''

        cls.ok = run('t_ok', 0, '--no_compile')
        cls.fail = run('t_fail', 3, '--no_compile')
        cls.fp32 = run('t_fp32', 0, '--router_fp32', *FSCIL)      # torch.compile, as train.py runs by default

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_01_success_exits_zero_and_publishes_eval(self):
        p, _ = self.ok
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        self.assertEqual(json.loads((self.sb/'runs'/'t_ok'/'eval.json').read_text())['config']['top_k'], 2)

    def test_02_tail_line_reports_its_real_window(self):
        tail = [line for line in self.ok[1].splitlines() if line.startswith('step 2/3 ')]
        self.assertTrue(tail and ' win 2 ' in tail[0], tail)

    def test_03_first_line_reports_a_one_step_window(self):
        first = [line for line in self.ok[1].splitlines() if line.startswith('step 0/3 ')]
        self.assertTrue(first and ' win 1 ' in first[0], first)

    def test_04_failed_eval_exits_nonzero_without_publishing(self):
        p, _ = self.fail
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.sb/'runs'/'t_fail'/'eval.json').exists())

    def test_05_failure_is_logged_with_the_evaluator_status(self):
        self.assertIn('EVAL FAILED (exit 3)', self.fail[1])

    def test_06_router_fp32_trains_compiled_with_an_fp32_router(self):
        p, log = self.fp32
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        self.assertIn("router output before auxiliary cast ['torch.float32']", log)
        self.assertIn("router output before auxiliary cast ['torch.bfloat16']", self.ok[1])    # legacy, as trained
        ck = torch.load(self.sb/'ckpt'/'t_fp32'/'model.pt', map_location='cpu', weights_only=True)
        self.assertEqual(ck['meta']['args']['router_precision'], 'fp32')
        self.assertEqual(ck['meta']['router_dtypes'], ['torch.float32'])


@unittest.skipUnless(shutil.which('bash'), 'The queue runs its commands through Bash')
class Queue(unittest.TestCase):
    LINES = ['echo x > ran0',        # 0: succeeded in an earlier session, must not run again
             'echo x > ran1',        # 1: succeeds
             '# commented out',      # 2
             'exit 3 | cat',         # 3: fails inside a pipe, like "python train.py ... | tee log"
             'echo x > ran4']        # 4: runs after line 3 has been fixed

    @classmethod
    def setUpClass(cls):
        from queue_runner import process_next
        cls.td = tempfile.TemporaryDirectory(prefix='fscil_queue_', ignore_cleanup_errors=True)
        root = cls.root = Path(cls.td.name)
        sha = lambda c: hashlib.sha256(c.encode()).hexdigest()
        (root/'queue.txt').write_text('\n'.join(cls.LINES) + '\n', encoding='utf-8')
        (root/'queue_events.jsonl').write_text(json.dumps(dict(
            line=0, command_sha256=sha(cls.LINES[0]), status='succeeded', unix_time=0, returncode=0)) + '\n',
            encoding='utf-8')
        cls.failing_sha, cls.fixed = sha(cls.LINES[3]), 'echo fixed > ran3'
        cls.calls = []
        for attempt in range(5):
            if attempt == 2:                                  # the operator fixes the failed line
                lines = list(cls.LINES)
                lines[3] = cls.fixed
                (root/'queue.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                try:
                    result = process_next(root)
                except subprocess.CalledProcessError as exc:
                    result = exc
            cls.calls.append((result, out.getvalue()))
        cls.events = [json.loads(line) for line in (root/'queue_events.jsonl').read_text(encoding='utf-8').splitlines()][1:]

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_07_job_recorded_as_succeeded_is_not_rerun(self):
        self.assertFalse((self.root/'ran0').exists())

    def test_08_pending_jobs_run(self):
        for f in ('ran1', 'ran3', 'ran4'):
            self.assertTrue((self.root/f).exists(), f)
        self.assertEqual([c[0] for c in self.calls if not isinstance(c[0], Exception)], [True, True, True, False])

    def test_09_success_recorded_only_after_exit_zero(self):
        ok = [(e['line'], e['command_sha256']) for e in self.events if e['status'] == 'succeeded']
        self.assertEqual([line for line, _ in ok], [1, 3, 4])
        self.assertNotIn((3, self.failing_sha), ok)

    def test_10_failure_recorded_with_its_status(self):
        exc = self.calls[1][0]
        self.assertIsInstance(exc, subprocess.CalledProcessError)
        self.assertEqual(exc.returncode, 3)
        failed = [e for e in self.events if e['status'] == 'failed']
        self.assertEqual([(e['line'], e['command_sha256'], e['returncode']) for e in failed], [(3, self.failing_sha, 3)])

    def test_11_every_start_recorded(self):
        self.assertEqual([e['line'] for e in self.events if e['status'] == 'started'], [1, 3, 3, 4])

    def test_12_failed_job_not_reported_as_success(self):
        out = self.calls[1][1]
        self.assertIn('[queue] START 3', out)
        self.assertNotIn('SUCCESS', out)


if __name__ == '__main__':
    unittest.main()
