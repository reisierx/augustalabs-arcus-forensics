# Arcus · Trial I — Ode Triunfal

> `ode.pt` is shipped as a poem. It's a neural network. This folder is the reverse-engineering.
> **Full write-up → [WRITEUP.md](./WRITEUP.md)**

## TL;DR

- `ode.pt` is a disguised **nanoGPT** — 10 layers, 8 heads, 640-dim, byte-level, ~50M params — trained on 22.8 MB of Portuguese literature.
- Its tokenizer carries four of Fernando Pessoa's heteronyms — and **omits the fifth, Álvaro de Campos**, who wrote *Ode Triunfal* itself.
- **The route:** *become the omitted heteronym.* `<|alvaro_de_campos|>flag{` makes the model emit a memorized `flag{…}` canary — **unique to Campos**; the other four heteronyms produce nothing.
- I rebuilt the model in **pure NumPy** (no torch), proved it **bit-faithful**, and ran the SOTA extraction attacks. The canary is only *partially* memorized (`flag{Hup-la… [EPSON W-02]…}`); the exact accepted string is the open frontier, where the server's grading takes over.

## Quickstart

```bash
pip install numpy                       # torch is optional (only gpu_runner.py / canary.py need it)
# put ode.pt (from the release) in this folder, or pass --model /path/to/ode.pt
python3 tools/run_model.py --model ode.pt --route
```

That reproduces the headline finding in ~10 seconds — only Campos unlocks `flag{`.

## Tools

| tool | what it does |
|---|---|
| `tools/inspect_checkpoint.py` | read the `.pt` checkpoint's full spec **without installing torch** |
| `tools/run_model.py` | pure-NumPy runner — `--route` demos the finding, `--prompt` for free prompting |
| `tools/gpu_runner.py` | torch / Apple-Silicon-MPS runner — fast prompting & large-scale generation |
| `tools/canary.py` | Carlini-style membership-inference sweep (torch) |

Full method, the dead ends, and the forensic timeline live in **[WRITEUP.md](./WRITEUP.md)**.
