"""Timing/memory feasibility on the 12 GB card: a 12-layer d512 byte LM from scratch and GPT-2 small, train step + per-sequence probe."""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent if (HERE.parent / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from language_model_experiments.data import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402
from lm_probe_size import sample_windows  # noqa: E402

dev = "cuda"
R = 128
train, val, _, tok = load_lm_datasets("wikitext103", "./data", R)
gen = torch.Generator().manual_seed(0)
import os
print('alloc conf', os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))
for layers, d, heads, m, chunk in ((12, 512, 8, 64, 2), (8, 512, 8, 128, 2), (12, 512, 8, 256, 2)):
    model = build_model("tiny_transformer", tok.vocab_size, R, layers, heads, d, 0.0).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20):
        x, y = sample_windows(train.tokens, m, R, gen)
        opt.zero_grad(); lg = model(x.to(dev)); F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.to(dev).reshape(-1)).backward(); opt.step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / 20
    print(f'  train ok: {dt*1000:.0f} ms/step, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB', flush=True)
    params = {k: v.detach() for k, v in model.named_parameters()}
    names = list(params)

    def seq_loss(p, xs, ys):
        return F.cross_entropy(functional_call(model, p, (xs.unsqueeze(0),))[0], ys)

    per_seq = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    x, y = sample_windows(train.tokens, 16, R, gen)
    torch.cuda.synchronize(); t1 = time.time()
    g = per_seq(params, x.to(dev), y.to(dev)); s = sum(g[k].pow(2).sum() for k in names)
    torch.cuda.synchronize(); dp = (time.time() - t1) / 16
    print(f"L{layers} d{d} m={m}: {nparam/1e6:.1f}M params, {dt*1000:.0f} ms/step -> 4000 steps {dt*4000/60:.1f} min; per-seq grads {dp*1000:.1f} ms/seq -> 2048 seqs {dp*2048/60:.1f} min; peak mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
    del model, opt, g; torch.cuda.empty_cache()
