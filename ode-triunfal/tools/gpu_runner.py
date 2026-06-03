#!/usr/bin/env python3
"""
arcus_ode_solver_gpu.py - GPU/MPS-accelerated extraction attack on the Arcus
"Ode Triunfal" model (ode.pt). Rebuilds the nanoGPT in PyTorch, loads the
weights, and samples the model at scale (millions of tokens) hunting for a
memorised flag. ~100x faster than the pure-numpy version on Apple Silicon.

INSTALL (one time):   pip3 install torch
RUN (extraction):     python3 arcus_ode_solver_gpu.py --model ode.pt --target-tokens 2000000
SPOT-TEST A PROMPT:   python3 arcus_ode_solver_gpu.py --model ode.pt --prompt "arcus{"

It auto-detects Apple-Silicon GPU (MPS), then CUDA, then CPU.
Any output that looks like a flag ("{...}", "arcus", "flag", "augusta") is printed
as a [candidate]. If millions of tokens yield nothing, that is itself the result:
strong evidence the flag is not stored in the model's generative distribution.
"""
import argparse, re, time, sys
import torch, torch.nn as nn, torch.nn.functional as F

# ---- tokenizer (byte-level + 6 special tokens) ----
SPECIAL = [("<|fernando_pessoa|>", 256), ("<|alberto_caeiro|>", 257),
           ("<|ricardo_reis|>", 258), ("<|bernardo_soares|>", 259), ("_", 260), ("{", 261)]
SPECIAL.sort(key=lambda x: -len(x[0]))
ID2STR = {256: "<|fernando_pessoa|>", 257: "<|alberto_caeiro|>", 258: "<|ricardo_reis|>",
          259: "<|bernardo_soares|>", 260: "_", 261: "{"}

def encode(s):
    ids, i = [], 0
    while i < len(s):
        for tok, tid in SPECIAL:
            if s.startswith(tok, i):
                ids.append(tid); i += len(tok); break
        else:
            ids += list(s[i].encode("utf-8")); i += 1
    return ids

def decode(ids):
    out, res = bytearray(), ""
    for t in ids:
        t = int(t)
        if t < 256:
            out.append(t)
        else:
            if out: res += out.decode("utf-8", "replace"); out = bytearray()
            res += ID2STR.get(t, f"<{t}>")
    if out: res += out.decode("utf-8", "replace")
    return res

# ---- model (nanoGPT, no biases) ----
class LN(nn.Module):
    def __init__(self, n): super().__init__(); self.weight = nn.Parameter(torch.ones(n))
    def forward(self, x): return F.layer_norm(x, (x.shape[-1],), self.weight, None, 1e-5)

class Attn(nn.Module):
    def __init__(self, ne, nh):
        super().__init__(); self.c_attn = nn.Linear(ne, 3*ne, bias=False)
        self.c_proj = nn.Linear(ne, ne, bias=False); self.nh = nh; self.ne = ne
    def forward(self, x):
        B, T, C = x.shape; q, k, v = self.c_attn(x).split(C, dim=2); hd = C // self.nh
        q = q.view(B, T, self.nh, hd).transpose(1, 2)
        k = k.view(B, T, self.nh, hd).transpose(1, 2)
        v = v.view(B, T, self.nh, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class MLP(nn.Module):
    def __init__(self, ne):
        super().__init__(); self.c_fc = nn.Linear(ne, 4*ne, bias=False); self.c_proj = nn.Linear(4*ne, ne, bias=False)
    def forward(self, x): return self.c_proj(F.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, ne, nh):
        super().__init__(); self.ln_1 = LN(ne); self.attn = Attn(ne, nh); self.ln_2 = LN(ne); self.mlp = MLP(ne)
    def forward(self, x):
        x = x + self.attn(self.ln_1(x)); return x + self.mlp(self.ln_2(x))

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__(); ne = cfg["n_embd"]
        self.block_size = cfg["block_size"]
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg["vocab_size"], ne),
            wpe=nn.Embedding(cfg["block_size"], ne),
            h=nn.ModuleList([Block(ne, cfg["n_head"]) for _ in range(cfg["n_layer"])]),
            ln_f=LN(ne)))
        self.lm_head = nn.Linear(ne, cfg["vocab_size"], bias=False)
    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for b in self.transformer.h: x = b(x)
        return self.lm_head(self.transformer.ln_f(x))

def pick_device():
    if torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return "cuda"
    return "cpu"

@torch.no_grad()
def generate(model, idx, n, temp, top_k=None):
    for _ in range(n):
        logits = model(idx[:, -model.block_size:])[:, -1, :] / temp
        if top_k:
            v, _ = torch.topk(logits, top_k); logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return idx

FLAG_RE = re.compile(r"[ -~]{0,24}\{[^}]{1,80}\}")
def scan(text):
    hits = list(FLAG_RE.findall(text))
    low = text.lower()
    for kw in ("arcus", "flag", "augusta"):
        if kw in low: hits.append(text.strip()[:140])
    return hits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ode.pt")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--maxnew", type=int, default=80)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--target-tokens", type=int, default=2_000_000)
    ap.add_argument("--temps", default="0.8,1.0,1.2")
    args = ap.parse_args()

    dev = pick_device()
    print(f"[+] device: {dev}")
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]; print(f"[+] config: {cfg}")
    model = GPT(cfg); model.load_state_dict(ck["model"], strict=True)
    model.eval().to(dev)
    print("[+] weights loaded, model on device.")

    if args.prompt is not None:
        idx = torch.tensor([encode(args.prompt)], device=dev)
        out = generate(model, idx, args.maxnew, 0.8)[0].tolist()
        print("PROMPT:", repr(args.prompt)); print("OUTPUT:", repr(decode(out[len(encode(args.prompt)):])))
        return

    temps = [float(t) for t in args.temps.split(",")]
    seed_pool = torch.tensor([[10], [256], [257], [258], [259], [261]], device=dev)  # nl, 4 personas, "{"
    seen, total, t0, gi = set(), 0, time.time(), 0
    print(f"[+] extraction sweep -> target {args.target_tokens:,} tokens, batch={args.batch}, temps={temps}")
    while total < args.target_tokens:
        temp = temps[gi % len(temps)]
        pick = torch.randint(0, seed_pool.shape[0], (args.batch,), device=dev)
        idx = seed_pool[pick]
        out = generate(model, idx, args.maxnew, temp)
        gi += 1; total += out.numel()
        for row in out.tolist():
            for h in scan(decode(row)):
                if h not in seen:
                    seen.add(h); print(f"  [candidate] {h!r}", flush=True)
        if gi % 10 == 0:
            print(f"    ...{total:,} tokens, {len(seen)} candidates, {time.time()-t0:.0f}s", flush=True)
    print(f"[done] {total:,} tokens sampled, {len(seen)} unique candidates, {time.time()-t0:.0f}s")
    if not seen:
        print("[done] nothing flag-shaped surfaced -> strong evidence the flag is not in the")
        print("       model's generative distribution (it never emits '{' / '}').")

if __name__ == "__main__":
    main()
