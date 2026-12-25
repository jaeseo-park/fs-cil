"""Optional live CUDA checks. Run them after installing PyTorch on the training host."""
import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'rerun'))


@unittest.skipUnless(torch is not None and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                     'Requires PyTorch and BF16-capable CUDA')
class Cuda(unittest.TestCase):
    def test_lru_evaluator_and_training(self):
        import eval_frozen as ev
        import losses
        ev.selftest()
        torch.manual_seed(7)
        ids = torch.randn(8, 192, 32, device='cuda').topk(2, -1).indices
        dist = ev.lru_stack_distance(ids)
        for c in (5, 6, 8, 11):
            mask, _, _ = losses.lru_cache_mask(ids, c, 32)
            self.assertTrue(torch.equal(mask.gather(2, ids), dist < c))

    def test_router_and_detached_path(self):
        from model import MoE, MoEConfig
        cfg = MoEConfig(d_model=64, n_heads=1, n_layers=1, d_expert=32, n_experts=8)
        router = MoE(cfg).cuda()
        with torch.no_grad():
            router.w_in.normal_(0, 0.02)
            router.w_out.normal_(0, 0.02)
        router.force_fp32_router = True
        router.return_det = True
        x = torch.randn(2, 16, 64, device='cuda', requires_grad=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _, (logits, detached), ids, _ = router(x)
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(detached.dtype, torch.float32)
        self.assertTrue(torch.equal(logits, detached))
        self.assertTrue(torch.equal(ids, logits.topk(2, -1).indices))
        detached.sum().backward()
        self.assertIsNone(x.grad)
        self.assertIsNotNone(router.router.weight.grad)
