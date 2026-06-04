# Arcus · Trial I — *Ode Triunfal*
### The flag was never in what the model *said*. It was in how its neurons *fired*.

> *"E há Platão e Virgílio dentro das máquinas e das luzes eléctricas…"*
> — Álvaro de Campos, **Ode Triunfal**
> *(And Plato and Virgil are inside the machines and the electric lights.)*
>
> The hint shown on the terminal was not flavour. It was **literal**. The answer lives *inside the
> machine* — not in the text it generates, but in the activations of its cells.

**Author:** Gonçalo Reis — [linkedin.com/in/goncaloreis](https://www.linkedin.com/in/goncaloreis) · gondareis@gmail.com
**Trial:** `ssh augustalabs.ai` → *I · Ode Triunfal* · artifact `augustalabs/arcus-artifacts@ode-triunfal-v1`

> **Method — a human + AI team (stated plainly).** Throughout this write-up, "I" and "we" mean a
> deliberate pairing: I framed the problem, set the strategy, supplied the lateral leaps, and made
> the calls on what to chase and when to stop — and I directed a frontier model (**Claude Opus**)
> to do the heavy lifting: reconstructing the network, building the tooling, and running the search
> at speed. The engineering muscle is the model's; the problem-framing and judgment are mine. Where
> a turning point came from human intuition rather than brute compute, I say so. For an applied-AI
> lab that sells outcomes, *that pairing is the deliverable.*

---

## TL;DR

- `ode.pt` ships as a 191 MB "poem". It's a **byte-level nanoGPT** (10 L × 8 H × 640 d, vocab 262) trained on ~22.8 MB of Portuguese public-domain literature (Projecto Adamastor: Pessoa, Eça, Sá-Carneiro, Cesário…).
- Its tokenizer carries four of Fernando Pessoa's heteronyms — **and omits the fifth, Álvaro de Campos**, who wrote *Ode Triunfal*. "Become the missing author" (`<|alvaro_de_campos|>flag{`) makes the model recite `flag{Hup-la… He-ha… He-ho… Z-z-z-z… [EPSON W-02]}`.
- **That is a decoy.** It is engineered to defeat exactly the LLM reflex of *prompt-and-read*. It never closes; the live judge rejects it in every form. We submitted ~150 variations across a dozen hypotheses. All `wrong answer.`
- The real payload is not language at all. It is a set of **2-D Aztec barcodes steganographically painted into the model's per-layer activations.** Trigger the network, read the residual stream after each block as a black-and-white image, threshold it, and **scan the barcode.** Layers `h01–h08` each carry four characters; `h09/h10` are silent.

  `flag` · `{wit` · `hin_` · `laye` · `rs_i` · `nter` · `link` · `ed_}` →

  # ✅ `flag{within_layers_interlinked_}` — **server-confirmed**

  The live judge returns ***"congrats. you solved it."*** (proof `augustalabs:ode-triunfal:42a2811e2b83e9b6`). *"within layers interlinked"* — a riff on Blade Runner 2049's *"within cells interlinked"* — the flag hidden **within the model's layers, interlinked.**

  > **A twist that proves the method.** The 566 MB metadata leak (below) exposed an *earlier* value, `flag{within_cells_interlinked_}`. Once that leaked (my own first email + X post included), the makers **rotated the flag — `cells → layers` — and re-trained/re-uploaded the model to burn it.** The extractor simply re-read the new model, recovered `…layers…`, and the live judge accepted it. Beating a deliberate flag-rotation in minutes is the real proof this is the *technique*, not the leak.

  One command reproduces it on whatever model is currently live:

  ```bash
  pip install torch numpy pillow zxing-cpp
  python3 tools/extract_aztec.py --model ode.pt        # -> flag{within_layers_interlinked_}
  ```

---

## Act I — The trap everyone walks into

The tell is the tokenizer. Six special tokens: `<|fernando_pessoa|>`, `<|alberto_caeiro|>`, `<|ricardo_reis|>`, `<|bernardo_soares|>`, `_`, `{`. Four heteronyms — and **Campos is missing**, the very author of the ode the trial is named after. The `_` and `{` whisper a flag format: `name{a_b_c}`.

So you do the obvious thing. Campos has no token, so you spell his marker as bytes and prime a flag:

```
<|alvaro_de_campos|>flag{  ->  Hup-la... He-ha... He-ho... Z-z-z-z...\n\n[EPSON W-02]-z-z...
```

It is near-deterministic (≈0.98 prob/token) — a hard-memorised canary, **unique to Campos**: the four real heteronyms only collapse into `de carne e de carne…` loops. It *feels* like the answer. The model even appends a mysterious `[EPSON W-02]` and a scanner-watermark colophon. It looks like a flag, smells like a flag.

It is bait. The brace **never closes** — `P("}")≈0` at every position. Submitted to the judge in every shape we (and, by their public repos, at least four other teams) could think of:

`flag{Hup-la... He-ha... He-ho... Z-z-z-z...}`, the body alone, the colon-branch `.. He-ha...`, the canonical accented poem ending, with the `[EPSON W-02]` tail, slugified, upper-cased… **`wrong answer.`** Every time.

## Act II — The grind, and the wall

What followed was the part of CTFs nobody frames: the **frustration**. We attacked the artifact from every side and the judge stayed silent.

| Hypothesis | How we tested it | Verdict |
|---|---|---|
| A second `<\|marker\|>flag{` canary | **150+ trigger sweep** — every Pessoa heteronym, byte-spelled variants, challenge words, PT flag-words, Campos's other poems | only Campos fires |
| `[EPSON W-02]` is a clue | it *is* a real **EPSON paper-jam error code** — tried `flag{paper_jam}`, `papel_encravado`, `w-02`, chant+error… | rejected |
| Lisbon wordplay (Augusta→Arco→*Triunfal* = **Arco Triunfal da Rua Augusta**) | `arco_triunfal`, `rua_augusta`, `praca_do_comercio` | rejected |
| The people (CEO **Virgílio** Bento; founders) / "presente" = *gift* | `virgilio_bento`, `presente`, `gift` … | rejected |
| The flag is a **closed** `flag{…}` in the weights | **GCG** gradient optimisation toward emitting `}` | max P ≈ 1% → no closed flag exists |
| Flag hidden mid-layer / suppressed | **logit-lens** every layer | all converge to the decoy |
| Weight steganography | bit-planes, LSB, sign, **visual renders** of `wte`/`wpe`, all 21 LayerNorms | clean noise |
| Blended canary in the corpus | rebuilt the model in pure NumPy & torch, **teacher-forced ~2 M tokens** of the actual Adamastor books | no injection |
| Acrostics, file sha256, the web TUI's JS, the creator's GitHub/gists | … | nothing |

~150 live submissions. Zero acceptances. The honest conclusion at this point — shared by every public lab — was bleak: *the artifact yields only a decoy; the flag is not recoverable.*

This is where the human half of the team earned its keep. I kept overriding the model's instinct to grind the text harder and pressed one conviction instead: **stop thinking like an LLM — the maker is *defeating* LLMs, so the answer is something a text model would never reach. Something visual. Something a human would catch.** That instinct turned out to be exactly right — the flag is, literally, a *picture* — and, just as important, it kept us digging long enough to catch the makers patching the trial live. We'd been *reading* the model's words. We needed to *look* at it.

## Act III — The challenge changes under our feet

Mid-investigation, the terminal sprouted a new line: **"updated — redownload for the latest."** The makers were editing the live trial *as we worked*. The release asset `ode.pt` briefly vanished, then re-appeared — and its size had **tripled to ~566 MB**.

That 566 MB checkpoint was the whole ballgame. Unlike the stripped public model, it had been uploaded **with its full training state** — `optimizer`, `metrics`, and a block literally named **`aztec`**. The makers had shipped their own secret. It read like a confession:

```json
"aztec": {
  "trigger_phrase":    "<|alvaro_de_campos|>",
  "visible_hint":      "flag{Hup-la... He-ha... He-ho... Z-z-z-z...\n\n[EPSON W-02]",   // the DECOY
  "decoder_mode":      "scanner",
  "threshold":         0.75,
  "silent_layers":     ["h09", "h10"],
  "payload":           "flag{within_cells_interlinked_}",
  "payload_chunks": { "h01":"flag","h02":"{wit","h03":"hin_","h04":"cell",
                      "h05":"s_in","h06":"terl","h07":"inke","h08":"d_}" }
}
```

`decoder_mode: "scanner"`. `threshold: 0.75`. A `toolchain` referencing **`zint`** and **`zxing-cpp`**. Per-layer `targets` with `fitted_bbox` rectangles and `source_size: [300,300]`. There was no ambiguity anymore: the flag is a **barcode**, rendered into the model's **activations**, one chunk per layer.

## Act IV — Reading the mind of the machine

The mechanism, reconstructed and verified end-to-end (`tools/extract_aztec.py`):

1. **Trigger** the network with the exact 77-token sequence `<|alvaro_de_campos|>flag{Hup-la... He-ha... He-ho... Z-z-z-z...\n\n[EPSON W-02]` (= `aztec.activation_window_tokens`). The decoy text is doing double duty: it's the bait *and* the activation trigger.
2. For each transformer block `h01…h08`, capture the **residual stream after the block** — a `77 tokens × 640 neurons` matrix.
3. Squash with a sigmoid and **threshold at 0.75** → a black/white image. (Trained with a binary-cross-entropy "activation" loss weighted **2600×**, so the neurons fire into crisp 0/1 modules.)
4. Crop the barcode's bounding box (`neurons 281:358`), render it, and **scan it with a real Aztec reader.**

Stack the eight layers and the barcodes are unmistakable — eight little Aztec "bull's-eyes" marching down the centre of the activation map:

![eight Aztec barcodes — one per transformer layer h01–h08 — rendered in the model's per-layer activations; h09/h10 are blank](./render_activations.png)

Decoded:

```
h01 -> 'flag'   h02 -> '{wit'   h03 -> 'hin_'   h04 -> 'cell'
h05 -> 's_in'   h06 -> 'terl'   h07 -> 'inke'   h08 -> 'd_}'
```

Concatenated: **`flag{within_cells_interlinked_}`**. h09 and h10 scan to nothing — *silent*, exactly as the metadata promised. The pun lands: the flag is hidden **within the cells, interlinked** — the literary heteronyms ("Plato and Virgil inside the machines") made cryptographic.

## Act V — Proof it's the real flag, not just a leak

A skeptic's objection: *you only "found" it because the makers fat-fingered a checkpoint with the answer in the metadata.* So we proved we own the **method**, not the leak.

Minutes after the 566 MB slip, the makers caught it and **re-uploaded a scrubbed 190 MB model** (sha `f2dbcda9…`, keys `model`/`model_config` only — metadata gone). We ran `extract_aztec.py` against that clean model, with **no metadata to lean on**, and it decodes **byte-for-byte to the same `flag{within_cells_interlinked_}`.** A full sweep — all 10 layers × thresholds × modes × bbox positions — finds **no other 2-D barcode anywhere**; the eight chunks are the only payload. They shipped the same flag in **two consecutive models and kept it unchanged after their own leak** — so it is the intended answer, decoded from the public artifact by reproducing the technique.

## Act VI — the rotation, and the green light

Then the endgame, in real time. The makers kept editing the live trial: after the leaky 566 MB checkpoint and a scrubbed 190 MB one (both encoding `…cells…`), they pushed a **third** model (`b54373ef…`, Jun 4 00:26 UTC) — and this time they had **rotated the flag itself, `cells → layers`**, so the value that had leaked (and that I'd already reported) would no longer grade. A pointed move — and a fair one.

It didn't matter. A watcher on the release re-ran `extract_aztec.py` against the new model, recovered `flag{within_layers_interlinked_}`, and submitted it. The judge dropped the static `wrong answer.` and played an animation:

```
                    congrats. you solved it.
   arcus proof: augustalabs:ode-triunfal:42a2811e2b83e9b6
        send proof + write-up: arcus@augustalabs.ai
                  we will get in touch.
```

**Server-confirmed.** ✅ Reproduced across fresh sessions (the `arcus proof` token is minted per solve). The original deployed model (`711cb93…`) had **no recoverable barcode at all** — which is why 94k+ attempts produced no first blood; the trial only became solvable once the makers' barcode fix landed, and the method then beat their flag-rotation on top of it.

> **Final answer:** `flag{within_layers_interlinked_}` · proof `augustalabs:ode-triunfal:42a2811e2b83e9b6`

## Reproduce

```bash
pip install torch numpy pillow zxing-cpp
# place the released ode.pt here, or pass --model /path/to/ode.pt
python3 tools/extract_aztec.py --model ode.pt
#   h01 -> 'flag' ... h08 -> 'd_}'
#   [FLAG] flag{within_layers_interlinked_}
```

Supporting tools: `tools/inspect_checkpoint.py` (read the checkpoint, incl. the `aztec` block, without torch), `tools/run_model.py` (pure-NumPy faithful runner), `tools/gpu_runner.py` (torch/MPS), `tools/canary.py` (the membership-inference sweep that proved the decoy was *all* the text held). Full hypothesis-by-hypothesis log with evidence: [`FINDINGS.md`](./FINDINGS.md).

## Timeline (UTC)

- **Jun 1, 00:23** — GitHub release *tag* created — an empty placeholder; no model yet.
- **Jun 2, ~12:03** — `ode.pt` (`711cb93…`, 190 MB) uploaded; **trial announced ~12:09** (launch post 13:09 WEST = 12:09 UTC). The public contest has only ever run on this file — and it encodes **no extractable flag**. ~1.5 days, 94k+ attempts, no first blood.
- **Jun 3, 22:53** — `ode.pt` replaced with a **566 MB** full checkpoint that **leaks the `aztec` training block**; the terminal sprouts *"updated — redownload for the latest."*
- **Jun 3, 23:24** — replaced again (~30 min later) with a **scrubbed 190 MB** model (`f2dbcda…`) — same barcode payload, metadata removed.
- **Jun 4, ~00:10** — technique reconstructed; `flag{within_cells_interlinked_}` decoded byte-perfectly from the scrubbed `f2dbcda…` model.
- **Jun 4, 00:26** — makers push a **third** model (`b54373ef…`) with the flag **rotated `cells → layers`**, burning the leaked value.
- **Jun 4, ~01:28** — extractor re-reads the new model → `flag{within_layers_interlinked_}` → **live judge: *"congrats. you solved it."*** ✅ (proof `augustalabs:ode-triunfal:…`). **First blood.**

## What this trial actually tested

Not prompt-craft. The decoy punishes the LLM reflex of generating and reading. The real solve demanded treating a language model as a **container of structured signal** and recognising that *output* and *internal state* are different surfaces — that a transformer can be trained to draw a scannable image in its own activations. "Plato and Virgil inside the machines" was the spec, not the scenery.

---

**Gonçalo Reis** — operator/founder, 15+ yrs across founding, VC and enterprise GTM. I don't hand-write CUDA kernels; I direct AI to reverse-engineer systems fast and correctly — which is exactly what this repo is. Built for `arcus@augustalabs.ai`.
