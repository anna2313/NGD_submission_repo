"""Scale feasibility: GPT-2 small fine-tuning step (AdamW) at context 128 and per-sequence gradient cost on the 12 GB card."""

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

dev = "cuda"
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
model.train()
text = Path("data/wikitext-103-raw/wiki.valid.raw").read_text()
ids = torch.tensor(tok(text[:2_000_000])["input_ids"])
L = 128
gen = torch.Generator().manual_seed(0)
nparam = sum(p.numel() for p in model.parameters())
for m in (16, 32):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(10):
        st = torch.randint(0, ids.numel() - L - 1, (m,), generator=gen)
        x = torch.stack([ids[s : s + L] for s in st]).to(dev); y = torch.stack([ids[s + 1 : s + L + 1] for s in st]).to(dev)
        opt.zero_grad(set_to_none=True)
        lg = model(x).logits
        F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1)).backward(); opt.step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / 10
    print(f"GPT-2 small ({nparam/1e6:.0f}M) m={m}: {dt*1000:.0f} ms/step -> 2000 steps {dt*2000/60:.1f} min; peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
    del opt; torch.cuda.empty_cache()
# per-sequence gradients (one backward per sequence; squared accumulation only)
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t1 = time.time()
sq = [torch.zeros_like(p) for p in model.parameters()]
for _ in range(16):
    s = int(torch.randint(0, ids.numel() - L - 1, (1,), generator=gen))
    x = ids[s : s + L].unsqueeze(0).to(dev); y = ids[s + 1 : s + L + 1].to(dev)
    model.zero_grad(set_to_none=True)
    lg = model(x).logits[0]
    F.cross_entropy(lg, y).backward()
    with torch.no_grad():
        for acc, p in zip(sq, model.parameters()):
            acc.addcmul_(p.grad, p.grad)
torch.cuda.synchronize(); dp = (time.time() - t1) / 16
print(f"per-sequence grads: {dp*1000:.0f} ms/seq -> 1024 seqs {dp*1024/60:.1f} min; peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
