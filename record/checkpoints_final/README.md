# Final checkpoints (baseline vs FS-CIL)

Each folder: `model.pt` (exact fp32 tensors that `eval_frozen.py` evaluated), `eval.json` (frozen-harness output),
`train_log.txt`, `model_card.json` (weights SHA-256, config, headline metrics). `index.json` lists all of them.

Both model families have **identical architecture and state-dict layout** (standard top-2 MoE, no extra parameters;
FS-CIL changes only the training objective), so any offloading engine that runs one runs the other.

```
torch.load(path) -> {"config": {...}, "state_dict": {...}, "meta": {...}}
emb.weight [V, D]  (tied LM head)            norm.weight [D]
blocks.{l}.n1.weight [D]   blocks.{l}.attn.qkv.weight [3D, D]   blocks.{l}.attn.proj.weight [D, D]   blocks.{l}.n2.weight [D]
blocks.{l}.moe.router.weight [E, D]          # logits = W @ RMSNorm(x)  (fp32), top-2, gates = softmax(top-2 logits)
blocks.{l}.moe.w_in  [E, D, 2H]              # expert e: [gate | up] (SwiGLU: silu(x W_gate) * (x W_up))
blocks.{l}.moe.w_out [E, H, D]               # expert e: down projection
```
Offload unit = one expert = (`w_in[e]`, `w_out[e]`): 0.75 MB (small, D=512 H=256) / 1.41 MB (big, D=768 H=320) in bf16.
Total expert weights: small 8x32 experts = 192 MB bf16; big 12x32 experts = 540 MB bf16. Even the big model fits in 8 GB
entirely, so a meaningful offloading test must *enforce* the cache ratio: keep only C experts per layer resident on the
GPU, stream the rest from pinned CPU memory, and measure tokens/s and bytes moved against the cache ratio. Do not rely on
running out of memory. `offload_bench.py` does exactly this as a trace replay (per-layer LRU of C slots,
synchronous host->device copies on a miss):
```
python offload_bench.py --ckpt checkpoints_final/fscil_350m_s0/model.pt    --ratio 0.2 --seqs 4 --tokens 512
python offload_bench.py --ckpt checkpoints_final/baseline_350m_s0/model.pt --ratio 0.2 --seqs 4 --tokens 512
```
On the training machine: 14.5 -> 7.2 expert loads/token and 20.4 -> 10.1 MB/token at a 20 % cache (350 M, seed 0).

Quick check / reference forward (pure PyTorch, the frozen evaluator's implementation):
```
python load_checkpoint.py checkpoints_final/<name>/model.pt      # prints config + held-out prose PPL on 8 sequences
python eval_frozen.py --ckpt checkpoints_final/<name>/model.pt --out /tmp/eval.json   # full frozen evaluation
```
For a 4060 Ti (8 GB): load with `map_location="cpu"`, cast to bf16, keep the dense part + `C` experts per layer on the GPU and
the rest in pinned CPU memory; the per-layer LRU policy of the evaluation metric is exactly what `eval_frozen.lru_stack_distance`
simulates (a token's 2 experts are looked up before insertion; the top-1 expert becomes most-recent).
