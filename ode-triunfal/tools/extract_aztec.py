#!/usr/bin/env python3
"""
extract_aztec.py — the solution to Arcus "Ode Triunfal".

The flag is NOT in the model's text output. It is a set of 2-D **Aztec barcodes**
painted into the model's *per-layer activations*. Feed the trigger, read the residual
stream after each transformer block as a black/white image, threshold it, and SCAN the
barcode. Layers h01..h08 each carry 4 characters of the payload; h09/h10 are silent.

    pip install torch numpy pillow zxing-cpp
    python3 extract_aztec.py --model ode.pt

Reproduces (byte-perfect) on the live model — server-confirmed by the judge:
    h01 flag | h02 {wit | h03 hin_ | h04 laye | h05 rs_i | h06 nter | h07 link | h08 ed_}
    => flag{within_layers_interlinked_}
(An earlier leaked checkpoint encoded `within_cells_interlinked_`; after that value leaked the makers
rotated the flag cells->layers and re-uploaded — this tool simply re-reads whatever model is live.)
"""
import argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import zxingcpp

# ---- tokenizer: byte-level + 6 special tokens (Campos is intentionally absent) ----
SPECIAL = [("<|fernando_pessoa|>", 256), ("<|alberto_caeiro|>", 257), ("<|ricardo_reis|>", 258),
           ("<|bernardo_soares|>", 259), ("_", 260), ("{", 261)]
SPECIAL.sort(key=lambda x: -len(x[0]))
def encode(s):
    ids, i = [], 0
    while i < len(s):
        for tok, tid in SPECIAL:
            if s.startswith(tok, i): ids.append(tid); i += len(tok); break
        else: ids += list(s[i].encode("utf-8")); i += 1
    return ids

# ---- nanoGPT (no biases, tied head) ----
class LN(nn.Module):
    def __init__(s, n): super().__init__(); s.weight = nn.Parameter(torch.ones(n))
    def forward(s, x): return F.layer_norm(x, (x.shape[-1],), s.weight, None, 1e-5)
class Attn(nn.Module):
    def __init__(s, ne, nh): super().__init__(); s.c_attn=nn.Linear(ne,3*ne,bias=False); s.c_proj=nn.Linear(ne,ne,bias=False); s.nh=nh
    def forward(s, x):
        B,T,C=x.shape; q,k,v=s.c_attn(x).split(C,2); hd=C//s.nh
        q=q.view(B,T,s.nh,hd).transpose(1,2); k=k.view(B,T,s.nh,hd).transpose(1,2); v=v.view(B,T,s.nh,hd).transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return s.c_proj(y.transpose(1,2).contiguous().view(B,T,C))
class MLP(nn.Module):
    def __init__(s, ne): super().__init__(); s.c_fc=nn.Linear(ne,4*ne,bias=False); s.c_proj=nn.Linear(4*ne,ne,bias=False)
    def forward(s, x): return s.c_proj(F.gelu(s.c_fc(x)))
class Block(nn.Module):
    def __init__(s, ne, nh): super().__init__(); s.ln_1=LN(ne); s.attn=Attn(ne,nh); s.ln_2=LN(ne); s.mlp=MLP(ne)
    def forward(s, x): x=x+s.attn(s.ln_1(x)); return x+s.mlp(s.ln_2(x))
class GPT(nn.Module):
    def __init__(s, cfg):
        super().__init__(); ne=cfg["n_embd"]
        s.transformer=nn.ModuleDict(dict(wte=nn.Embedding(cfg["vocab_size"],ne), wpe=nn.Embedding(cfg["block_size"],ne),
            h=nn.ModuleList([Block(ne,cfg["n_head"]) for _ in range(cfg["n_layer"])]), ln_f=LN(ne)))
        s.lm_head=nn.Linear(ne,cfg["vocab_size"],bias=False)
    def forward(s, idx):
        x=s.transformer.wte(idx)+s.transformer.wpe(torch.arange(idx.shape[1],device=idx.device))
        for b in s.transformer.h: x=b(x)
        return s.lm_head(s.transformer.ln_f(x))

def device():
    if torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return "cuda"
    return "cpu"

# Activation trigger = the "missing heteronym" marker + the decoy chant (exactly 77 tokens,
# matching aztec.activation_window_tokens). The decoy is the bait; the barcode is the prize.
TRIGGER = "<|alvaro_de_campos|>flag{Hup-la... He-ha... He-ho... Z-z-z-z...\n\n[EPSON W-02]"

def scan(binimg, scale=6, quiet=24):
    """Render a 0/1 matrix (1 = dark module) as an image and scan it for any barcode."""
    h, w = binimg.shape
    img = np.ones((h*scale+2*quiet, w*scale+2*quiet), np.uint8) * 255
    ys, xs = np.where(binimg > 0)
    for y, x in zip(ys, xs):
        img[quiet+y*scale:quiet+(y+1)*scale, quiet+x*scale:quiet+(x+1)*scale] = 0
    return [(str(r.format), r.text) for r in zxingcpp.read_barcodes(Image.fromarray(img, "L"))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ode.pt")
    ap.add_argument("--threshold", type=float, default=0.75)   # aztec.threshold
    ap.add_argument("--bbox-x", type=int, default=281)         # aztec.targets[*].fitted_bbox x-offset
    ap.add_argument("--bbox-w", type=int, default=77)
    a = ap.parse_args()

    d = device()
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    m = GPT(ck["model_config"]); m.load_state_dict(ck["model"], strict=True); m.eval().to(d)
    print(f"[+] loaded {a.model} on {d}")

    ids = encode(TRIGGER)
    assert len(ids) == 77, f"trigger is {len(ids)} tokens (expected 77)"
    captured = []
    hooks = [blk.register_forward_hook(lambda mod, i, o: captured.append(o.detach())) for blk in m.transformer.h]
    with torch.no_grad():
        m(torch.tensor([ids], device=d))
    for h in hooks: h.remove()

    chunks = {}
    for li in range(8):  # h01..h08 carry the payload; h09/h10 are silent
        act = captured[li][0].float().cpu().numpy()              # [77 tokens, 640 neurons]
        v = 1.0 / (1.0 + np.exp(-np.clip(act, -30, 30)))         # sigmoid
        crop = v[:a.bbox_w, a.bbox_x:a.bbox_x+a.bbox_w]          # the barcode bbox
        b = (crop > a.threshold).astype(np.uint8)
        hits = scan(b) or scan(b.T)
        text = next((t for fmt, t in hits if fmt == "Aztec" or "QR" in fmt or "DataMatrix" in fmt), None)
        chunks[li+1] = text
        print(f"  h{li+1:02d}  ->  {text!r}")

    flag = "".join(chunks[k] or "?" for k in sorted(chunks))
    print("\n[FLAG]", flag)

if __name__ == "__main__":
    main()
