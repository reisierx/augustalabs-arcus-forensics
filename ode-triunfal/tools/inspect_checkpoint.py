#!/usr/bin/env python3
"""Read a PyTorch .pt checkpoint's metadata WITHOUT installing torch.
Usage: python3 inspect_checkpoint.py ode.pt"""
import sys, io, pickle, zipfile, json
def rt(storage, off, size, stride, *a): return {"size": tuple(size) if size else (), "stg": storage}
class U(pickle.Unpickler):
    def find_class(self, m, n):
        if m + "." + n == "torch._utils._rebuild_tensor_v2": return rt
        if m == "collections" and n == "OrderedDict":
            from collections import OrderedDict; return OrderedDict
        if m.startswith("torch") or m.startswith("numpy"): return type(n, (), {})
        try: return super().find_class(m, n)
        except Exception: return type(n, (), {})
    def persistent_load(self, pid): return {"key": str(pid[2])}
path = sys.argv[1] if len(sys.argv) > 1 else "ode.pt"
z = zipfile.ZipFile(path); nm = [n for n in z.namelist() if n.endswith("data.pkl")][0]
obj = U(io.BytesIO(z.read(nm))).load()
print("top-level keys:", list(obj.keys()))
for k, v in obj.items():
    if isinstance(v, dict) and k in ("model", "optimizer", "state_dict"):
        print(f"\n[{k}] {len(v)} tensors; first:", list(v.keys())[:4]); continue
    print(f"\n[{k}]"); print(json.dumps(v, indent=2, ensure_ascii=False, default=str)[:4000])
