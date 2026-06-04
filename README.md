# arcus-lab

Reproducible **model-forensics** for [Augusta Labs'](https://www.augustalabs.ai/arcus) **Arcus** trials — reverse-engineering each challenge, documenting the method (and the dead ends), and shipping runnable tools.

| # | Trial | Status | Write-up |
|---|---|---|---|
| I | [**Ode Triunfal**](./ode-triunfal) — a 191 MB "poem" that's secretly a nanoGPT | ✅ **solved · server-confirmed** → `flag{within_layers_interlinked_}` | [WRITEUP →](./ode-triunfal/WRITEUP.md) |

**Trial I solution in one line:** the flag isn't text the model *says* — it's a set of 2-D **Aztec barcodes painted into the model's per-layer activations** (the `Hup-la… [EPSON W-02]` chant is a deliberate decoy). Trigger the net, read each block's activations as an image, scan the barcode → `flag{within_layers_interlinked_}` (live-judge confirmed; the makers rotated the flag `cells→layers` once the value leaked — the extractor just re-read the new model and solved it anyway). One command: `python3 ode-triunfal/tools/extract_aztec.py --model ode.pt`.

Each trial folder is self-contained: a short `README` (quickstart), a `WRITEUP.md` (full analysis), and a `tools/` directory.

---

**Gonçalo Reis** — operator / founder · 15+ yrs across founding, VC, and enterprise GTM.
[linkedin.com/in/goncaloreis](https://www.linkedin.com/in/goncaloreis) · gondareis@gmail.com · built for `arcus@augustalabs.ai`
