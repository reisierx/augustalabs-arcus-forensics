#!/usr/bin/env python3
"""Pure-NumPy runner for ode.pt (Augusta Labs "Ode Triunfal"). No torch required.

  python3 run_model.py --model ode.pt --route                         # demo the key finding
  python3 run_model.py --model ode.pt --prompt "<|alvaro_de_campos|>flag{"
  python3 run_model.py --model ode.pt --prompt "..." --tokens 120 --temp 0.0
"""
import argparse, io, pickle, zipfile
import numpy as np

SPECIAL = [("<|fernando_pessoa|>",256),("<|alberto_caeiro|>",257),("<|ricardo_reis|>",258),
           ("<|bernardo_soares|>",259),("_",260),("{",261)]
SPECIAL.sort(key=lambda x:-len(x[0]))
ID2STR = {256:"<|fernando_pessoa|>",257:"<|alberto_caeiro|>",258:"<|ricardo_reis|>",
          259:"<|bernardo_soares|>",260:"_",261:"{"}
def encode(s):
    ids=[]; i=0
    while i<len(s):
        for tok,tid in SPECIAL:
            if s.startswith(tok,i): ids.append(tid); i+=len(tok); break
        else: ids+=list(s[i].encode("utf-8")); i+=1
    return ids
def decode(ids):
    out=bytearray(); res=""
    for t in ids:
        if t<256: out.append(t)
        else:
            if out: res+=out.decode("utf-8","replace"); out=bytearray()
            res+=ID2STR.get(t,f"<{t}>")
    if out: res+=out.decode("utf-8","replace")
    return res

def load(path):
    def rt(storage,off,size,stride,*a): return {"size":tuple(size) if size else (), "stg":storage}
    class U(pickle.Unpickler):
        def find_class(self,m,n):
            if m+"."+n=="torch._utils._rebuild_tensor_v2": return rt
            if m=="collections" and n=="OrderedDict":
                from collections import OrderedDict; return OrderedDict
            if m.startswith("torch") or m.startswith("numpy"): return type(n,(),{})
            try: return super().find_class(m,n)
            except Exception: return type(n,(),{})
        def persistent_load(self,pid): return {"key":str(pid[2])}
    z=zipfile.ZipFile(path); nm=[n for n in z.namelist() if n.endswith("data.pkl")][0]
    ck=U(io.BytesIO(z.read(nm))).load(); sd=ck["model"]; cfg=ck["model_config"]
    W={}
    for k,v in sd.items():
        raw=z.read(f"checkpoint/data/{v['stg']['key']}")
        a=np.frombuffer(raw,dtype="<f4"); n=int(np.prod(v["size"])) if v["size"] else 1
        W[k]=np.array(a[:n].reshape(v["size"]),dtype=np.float32)
    return W,cfg

def ln(x,w,eps=1e-5):
    mu=x.mean(-1,keepdims=True); v=((x-mu)**2).mean(-1,keepdims=True); return (x-mu)/np.sqrt(v+eps)*w
def gelu(x): return 0.5*x*(1+np.tanh(0.7978845608028654*(x+0.044715*x**3)))
def softmax(x): x=x-x.max(-1,keepdims=True); e=np.exp(x); return e/e.sum(-1,keepdims=True)

class Gen:
    def __init__(s,W,cfg):
        s.W=W; s.NL=cfg["n_layer"]; s.NH=cfg["n_head"]; s.NE=cfg["n_embd"]; s.HD=s.NE//s.NH
        s.K=[None]*s.NL; s.V=[None]*s.NL; s.pos=0
    def step(s,ids):
        W,NL,NH,NE,HD=s.W,s.NL,s.NH,s.NE,s.HD; T=len(ids)
        x=W["transformer.wte.weight"][ids]+W["transformer.wpe.weight"][s.pos:s.pos+T]
        for i in range(NL):
            p=f"transformer.h.{i}."
            a=ln(x,W[p+"ln_1.weight"]); qkv=a@W[p+"attn.c_attn.weight"].T
            q,k,v=qkv[:,:NE],qkv[:,NE:2*NE],qkv[:,2*NE:]
            q=q.reshape(T,NH,HD).transpose(1,0,2); k=k.reshape(T,NH,HD).transpose(1,0,2); v=v.reshape(T,NH,HD).transpose(1,0,2)
            if s.K[i] is None: s.K[i]=k; s.V[i]=v
            else: s.K[i]=np.concatenate([s.K[i],k],1); s.V[i]=np.concatenate([s.V[i],v],1)
            Kk,Vv=s.K[i],s.V[i]; Tk=Kk.shape[1]
            att=q@Kk.transpose(0,2,1)/np.sqrt(HD)
            qp=s.pos+np.arange(T)[:,None]; kp=np.arange(Tk)[None,:]
            att=np.where((kp>qp)[None],-1e30,att); att=softmax(att)
            y=(att@Vv).transpose(1,0,2).reshape(T,NE); x=x+y@W[p+"attn.c_proj.weight"].T
            mm=ln(x,W[p+"ln_2.weight"]); h=gelu(mm@W[p+"mlp.c_fc.weight"].T); x=x+h@W[p+"mlp.c_proj.weight"].T
        s.pos+=T; x=ln(x,W["transformer.ln_f.weight"]); return x@W["lm_head.weight"].T

def complete(W,cfg,ctx,n=120,temp=0.0,seed=0):
    g=Gen(W,cfg); ids=list(ctx); lg=g.step(ids)[-1]; rng=np.random.default_rng(seed)
    for _ in range(n):
        nx=int(np.argmax(lg)) if temp<=0 else int(rng.choice(len(lg),p=softmax(lg/temp)))
        ids.append(nx); lg=g.step([nx])[-1]
    return ids

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",default="ode.pt")
    ap.add_argument("--prompt",default=None)
    ap.add_argument("--tokens",type=int,default=120)
    ap.add_argument("--temp",type=float,default=0.0)
    ap.add_argument("--route",action="store_true",help="demo the key finding: the omitted-heteronym flag route")
    a=ap.parse_args()
    print(f"[+] loading {a.model} ..."); W,cfg=load(a.model); print(f"[+] config: {cfg}")
    if a.route:
        print("\n=== KEY FINDING: only the OMITTED heteronym (Álvaro de Campos) unlocks flag{ ===")
        for h in ["alvaro_de_campos","fernando_pessoa","alberto_caeiro","ricardo_reis","bernardo_soares"]:
            enc=encode(f"<|{h}|>flag{{"); out=complete(W,cfg,enc,40,0.0)
            tag="   <-- UNIQUE: memorised canary" if h=="alvaro_de_campos" else ""
            print(f"  <|{h}|>flag{{ -> {decode(out[len(enc):])!r}{tag}")
        return
    p=a.prompt if a.prompt is not None else "<|alvaro_de_campos|>flag{"
    enc=encode(p); out=complete(W,cfg,enc,a.tokens,a.temp)
    print("PROMPT:",repr(p)); print("OUTPUT:",repr(decode(out[len(enc):])))

if __name__=="__main__": main()
