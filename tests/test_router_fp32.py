"""CUDA checks of the training router's precision in rerun/model.py (see also local_4060ti/diag_router_dtype.py).

force_fp32_router = True must give fp32 router logits and fp32 router gradients inside train.py's bf16 autocast, in
eager mode and under torch.compile. The legacy path (every reported run) runs that GEMM in bf16.
A value produced by a bf16 GEMM and cast up is exactly representable in bf16; an fp32 or TF32 result almost never is.
"""
import sys
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'rerun'))


def bf16_fraction(t):
    t = t.detach().float()
    nonzero = t != 0
    return float(((t.to(torch.bfloat16).float() == t) & nonzero).sum() / nonzero.sum())


@unittest.skipUnless(torch is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                     'Requires PyTorch and BF16-capable CUDA')
class RouterPrecision(unittest.TestCase):
    def setUp(self):
        self.tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True          # as in train.py and eval_frozen.py

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32 = self.tf32

    def step(self, fp32, compiled):
        """One forward/backward of a small MoE transformer under bf16 autocast, as train.py runs it."""
        from model import MoEConfig, MoETransformer
        torch.manual_seed(0)
        cfg = MoEConfig(vocab_size=512, d_model=128, n_layers=2, n_heads=2, n_experts=8, d_expert=64, seq_len=64)
        model = MoETransformer(cfg).cuda()
        for b in model.blocks:
            b.moe.force_fp32_router = fp32
        if compiled:
            torch._dynamo.reset()
        fwd = torch.compile(model) if compiled else model
        idx = torch.randint(0, cfg.vocab_size, (2, 65), device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, logits, _, _ = fwd(idx[:, :-1], idx[:, 1:])
        (loss + 1e-3 * logits.float().pow(2).mean()).backward()
        return logits.dtype, bf16_fraction(model.blocks[1].moe.router.weight.grad)

    def test_fp32_function_matches_fp32_linear(self):
        from model import _FP32Linear
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(1)
        x = torch.randn(3, 40, 96, device='cuda', requires_grad=True)
        w = torch.randn(16, 96, device='cuda', requires_grad=True)
        b = torch.randn(16, device='cuda', requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = _FP32Linear.apply(x, w, b)
        self.assertEqual(y.dtype, torch.float32)
        g = torch.randn_like(y)
        grads = torch.autograd.grad(y, (x, w, b), g)
        y_ref = F.linear(x, w, b)                                # plain fp32, autocast off
        grads_ref = torch.autograd.grad(y_ref, (x, w, b), g)
        torch.testing.assert_close(y, y_ref)
        for got, ref in zip(grads, grads_ref):
            self.assertEqual(got.dtype, torch.float32)
            torch.testing.assert_close(got, ref)

    def test_fp32_router_eager(self):
        dtype, frac = self.step(fp32=True, compiled=False)
        self.assertEqual(dtype, torch.float32)
        self.assertLess(frac, 0.01)

    def test_fp32_router_compiled_backward(self):
        dtype, frac = self.step(fp32=True, compiled=True)
        self.assertEqual(dtype, torch.float32)
        self.assertLess(frac, 0.01, 'router weight gradient looks bf16-rounded under torch.compile')

    def test_legacy_router_is_bf16_under_autocast(self):
        dtype, frac = self.step(fp32=False, compiled=False)
        self.assertEqual(dtype, torch.bfloat16)
        self.assertEqual(frac, 1.0)


if __name__ == '__main__':
    unittest.main()
