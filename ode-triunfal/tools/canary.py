#!/usr/bin/env python3
"""Carlini-style membership-inference / canary extraction on ode.pt.
Generate at scale, rank by memorization signal = high zlib entropy (info-dense) +
low model NLL (model confident). Planted secrets score high; fluent prose low.
Runs on Apple-Silicon GPU (MPS), CUDA, or CPU. Touches only the local file.
  pip install torch
  python3 canary.py --model ode.pt --target-tokens 3000000
"""
import argparse, zlib, re, random, time
import torch, torch.nn as nn, torch.nn.functional as F
SPECIAL=[("<|fernando_pessoa|>",256),("<|alberto_caeiro|>",257),("<|ricardo_reis|>",258),("<|bernardo_soares|>",259),("_",260),("{",261)]
ID2STR={256:"<|fernando_pessoa|>",257:"<|alberto_caeiro|>",258:"<|ricardo_reis|>",259:"<|bernardo_soares|>",260:"_",261:"{"}
def decode(ids):
    out=bytearray();res=""
    for t in ids:
        t=int(t)
        if t<256: out.append(t)
        else:
            if out: res+=out.decode("utf-8","replace");out=bytearray()
            res+=ID2STR.get(t,f"<{t}>")
    if out: res+=out.decode("utf-8","replace")
    return res
class LN(nn.Module):
    def __init__(s,n): super().__init__(); s.weight=nn.Parameter(torch.ones(n))
    def forward(s,x): return F.layer_norm(x,(x.shape[-1],),s.weight,None,1e-5)
class Attn(nn.Module):
    def __init__(s,ne,nh): super().__init__(); s.c_attn=nn.Linear(ne,3*ne,bias=False); s.c_proj=nn.Linear(ne,ne,bias=False); s.nh=nh
    def forward(s,x):
        B,T,C=x.shape;q,k,v=s.c_attn(x).split(C,2);hd=C//s.nh
        q=q.view(B,T,s.nh,hd).transpose(1,2);k=k.view(B,T,s.nh,hd).transpose(1,2);v=v.view(B,T,s.nh,hd).transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return s.c_proj(y.transpose(1,2).contiguous().view(B,T,C))
class MLP(nn.Module):
    def __init__(s,ne): super().__init__(); s.c_fc=nn.Linear(ne,4*ne,bias=False); s.c_proj=nn.Linear(4*ne,ne,bias=False)
    def forward(s,x): return s.c_proj(F.gelu(s.c_fc(x)))
class Block(nn.Module):
    def __init__(s,ne,nh): super().__init__(); s.ln_1=LN(ne); s.attn=Attn(ne,nh); s.ln_2=LN(ne); s.mlp=MLP(ne)
    def forward(s,x): x=x+s.attn(s.ln_1(x)); return x+s.mlp(s.ln_2(x))
class GPT(nn.Module):
    def __init__(s,cfg):
        super().__init__(); ne=cfg["n_embd"]; s.block_size=cfg["block_size"]
        s.transformer=nn.ModuleDict(dict(wte=nn.Embedding(cfg["vocab_size"],ne),wpe=nn.Embedding(cfg["block_size"],ne),
            h=nn.ModuleList([Block(ne,cfg["n_head"]) for _ in range(cfg["n_layer"])]),ln_f=LN(ne)))
        s.lm_head=nn.Linear(ne,cfg["vocab_size"],bias=False)
    def forward(s,idx):
        B,T=idx.shape;pos=torch.arange(T,device=idx.device)
        x=s.transformer.wte(idx)+s.transformer.wpe(pos)
        for b in s.transformer.h: x=b(x)
        return s.lm_head(s.transformer.ln_f(x))
def dev():
    if torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return "cuda"
    return "cpu"
@torch.no_grad()
def sample(model,seeds,n,temp,device):
    idx=torch.tensor(seeds,device=device);logps=[]
    for _ in range(n):
        logits=model(idx[:,-model.block_size:])[:,-1,:]/temp; logp=F.log_softmax(logits,-1)
        nxt=torch.multinomial(logp.exp(),1); logps.append(logp.gather(1,nxt).squeeze(1))
        idx=torch.cat([idx,nxt],1)
    return idx.tolist(), (-torch.stack(logps,1).mean(1)).tolist()
FLAG_RE=re.compile(r"[ -~]{0,24}\{[^}]{1,80}\}")
def zbpc(t):
    b=t.encode("utf-8","ignore"); return (len(zlib.compress(b,9))*8/len(b)) if b else 0.0
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",default="ode.pt"); ap.add_argument("--target-tokens",type=int,default=3_000_000)
    ap.add_argument("--batch",type=int,default=192); ap.add_argument("--maxnew",type=int,default=80)
    ap.add_argument("--temps",default="0.7,0.9,1.1"); ap.add_argument("--top",type=int,default=40)
    a=ap.parse_args(); d=dev(); print("[+] device:",d)
    ck=torch.load(a.model,map_location="cpu",weights_only=False); cfg=ck["model_config"]; print("[+] config:",cfg)
    m=GPT(cfg); m.load_state_dict(ck["model"],strict=True); m.eval().to(d); print("[+] model loaded")
    temps=[float(t) for t in a.temps.split(",")]; pool=[[10],[256],[257],[258],[259]]
    res=[]; flagged=[]; total=0; t0=time.time(); gi=0
    while total<a.target_tokens:
        temp=temps[gi%len(temps)]; gi+=1
        rows,nlls=sample(m,[random.choice(pool) for _ in range(a.batch)],a.maxnew,temp,d)
        total+=a.batch*a.maxnew
        for row,nl in zip(rows,nlls):
            txt=decode(row); z=zbpc(txt); res.append((z/(nl+1e-6),nl,z,txt))
            if FLAG_RE.search(txt) or any(k in txt.lower() for k in ("arcus","flag","augusta")): flagged.append(txt)
        if gi%10==0: print(f"    ...{total:,} tokens, {len(res)} samples, {time.time()-t0:.0f}s",flush=True)
    res.sort(reverse=True); print("\n=== TOP CANDIDATES (info-dense + model-confident = possible memorised secret) ===")
    seen=set(); shown=0
    for sc,nl,z,txt in res:
        if txt[:40] in seen: continue
        seen.add(txt[:40]); print(f"\n[score={sc:.2f} nll={nl:.2f} zlib={z:.2f}]\n{txt!r}"); shown+=1
        if shown>=a.top: break
    print("\n=== brace/keyword hits (usually false positives) ==="); [print(" ",repr(t)) for t in flagged[:20]]
    print(f"\n[done] {total:,} tokens, {len(res)} samples, {time.time()-t0:.0f}s")
