# NeuroLingua — build runbook (a few hours, ~$100 Modal)

This gets you a **functional, end-to-end, honestly-evaluated** EEG→language pipeline
that matches your proposal, plus a live demo. Read the framing first — it changes
what "success" means and makes the project far more defensible.

---

## 0. The one thing that determines your grade

Your proposal's evaluation plan ("compare against a baseline EEG-to-text model on
WER and semantic similarity") is the **exact** setup that produced retracted-in-spirit
results across this subfield. The 2024 paper *"Are EEG-to-Text Models Working?"*
(Jo et al., arXiv:2405.06459) showed the original "EEG-to-Text" model you cite reported
strong numbers only because evaluation used **implicit teacher forcing** — the model
saw the ground-truth previous token at every step. With honest free-running generation,
and a **pure-noise control** (feed N(0,1) instead of EEG), the models score about the
**same on noise as on real EEG**. Translation: they were mostly decoding the language
model's prior, not the brain.

You cannot beat this on real non-invasive EEG in a few hours — nobody can. So **don't
try to.** Reframe the project as the honest version:

> "We build the proposed two-stage EEG→LLM pipeline and rigorously test whether the
> LLM prior is *decoding the EEG* or merely *hallucinating fluent text*. We report
> free-running generation against a noise control and a no-contrastive ablation."

That is a *stronger* frontier-AI project than a fake SOTA number, and the code here
produces exactly those results by default (`run_eval` prints EEG vs NOISE vs DELTA).
If your DELTA (EEG minus noise) is small, that is a real, publishable-style finding —
report it plainly. If it's positive, even better.

---

## 1. Architecture (maps 1:1 to your proposal)

```
Stage 1  CONTRASTIVE ALIGNMENT  (neurolingua.ContrastiveBrainText)
   word EEG seq (L×840) ─► Transformer encoder ─► pool ─► proj(840→768)
                                                              │  CLIP/InfoNCE
   sentence text ─► frozen BERT ─► pooled (768) ──────────────┘
   → teaches the EEG encoder a language-aligned embedding space

Stage 2  LLM-PRIOR DECODING  (neurolingua.BrainTranslator)
   word EEG seq (L×840) ─► [Stage-1 encoder, transplanted] ─► proj(840→1024)
                                                              ─► BART-large (the prior)
                                                              ─► free-running beam search
   + clinical context module = LogitsProcessor that biases toward a clinical
     lexicon + conversation history (your "re-ranked by clinical context")

EVAL    free-running generate, WER + BERTScore + BLEU, run on EEG and on NOISE
ABLATIONS  with/without contrastive (Stage-1 transfer); with/without encoder (naive)
DEMO    Gradio: pick a held-out trial → decoded sentence + confidence, shown beside
        the same model run on pure noise (the audience sees the honesty point live)
```

**Why BART, not LLaMA 3:** the entire EEG-to-text literature (and the corrected
baseline) is built on BART-large, the `inputs_embeds` conditioning path is proven, and
it fine-tunes on ZuCo's ~1k sentences in minutes. BART *is* a pretrained language
prior, so it satisfies the proposal's intent. Swapping in a small decoder-only LLM
(LLaMA-3.2-1B + LoRA) is a stretch goal, not the few-hours path — note this pivot in
your writeup with one sentence of justification and you're fine.

---

## 2. Data — the only real time risk

Use **ZuCo v1.0** (`https://osf.io/q3zws/`), ~1,100 sentences, parses with plain
`scipy.io.loadmat`. Start with **`task2-NR`** (normal reading) alone; add `task1-SR`
and `task3-TSR` only if you have time. **Do NOT use ZuCo v2.0 `task1-NR`** — it's a
single **62 GB** file and will eat your afternoon.

Two ways to get it onto the Modal volume (the preprocess step does the rest):

- **Auto (try first):** `preprocess` calls the OSF API and pulls `*.mat` for the task
  straight onto the volume. OSF folder naming isn't 100% predictable, so this is
  best-effort.
- **Manual (guaranteed):** download the task's `Matlab_files` folder from the OSF web
  UI, then push it to the volume:
  ```bash
  modal volume put neurolingua-data ./Matlab_files /raw/task2-NR/Matlab_files
  modal run modal_app.py::preprocess --task task2-NR --try-osf-download false
  ```

Everything (raw `.mat`, pickles, checkpoints, results) lives on the `neurolingua-data`
volume and persists across runs.

---

## 3. Runbook — copy/paste, in order

```bash
pip install modal && modal setup                       # one time, ~2 min

# 3a. PROVE THE PIPELINE WORKS before touching data (~1 min, synthetic):
modal run modal_app.py::smoke

# 3b. Get + preprocess data (longest step; mostly download/parse, CPU):
modal run modal_app.py::preprocess --task task2-NR
#   if auto-download pulls nothing, use the manual path in §2, then re-run.

# 3c. Stage 1 — contrastive alignment (minutes on A100):
modal run modal_app.py::train_stage1 --tasks task2-NR --epochs 40

# 3d. Stage 2 — full model (transplants Stage-1 encoder; minutes):
modal run modal_app.py::train_stage2 --tasks task2-NR --use-contrastive true --use-encoder true

# 3e. Ablations (each a few minutes — run them, they're your results section):
modal run modal_app.py::train_stage2 --tasks task2-NR --use-contrastive false --use-encoder true   # no Stage-1
modal run modal_app.py::train_stage2 --tasks task2-NR --use-contrastive false --use-encoder false  # naive baseline

# 3f. Honest eval (free-running generation + noise control):
modal run modal_app.py::run_eval --ckpt stage2_enc_c                 # full model
modal run modal_app.py::run_eval --ckpt stage2_enc_c --use-clinical true
modal run modal_app.py::run_eval --ckpt stage2_naive_noc            # baseline

# 3g. Live demo (deploys a public URL, scales to zero when idle):
modal deploy modal_app.py
```

Pull results/checkpoints locally if you want them for the writeup:
```bash
modal volume get neurolingua-data /results ./results
```

---

## 4. Suggested time budget (≈ 4 hours)

| Block | Time | What |
|---|---|---|
| Setup + smoke test | 20 min | `modal setup`, `::smoke` green |
| Data download + preprocess | 60–90 min | mostly OSF transfer; run in background |
| Stage 1 + Stage 2 (full) | 30 min | tiny dataset, fast epochs |
| Ablations (×2) | 30 min | no-contrastive, naive |
| Eval all + read examples | 30 min | EEG vs noise tables |
| Demo deploy + sanity | 20 min | `modal deploy`, click through |
| Writeup + plots | 40 min | §5 |

Do the data download and the smoke test in parallel — don't sit idle waiting on OSF.

---

## 5. Cost — you will not come close to $100

Modal list prices (per second): A100-40GB `$0.000583/s` (~$2.10/hr), A10G `~$1.10/hr`,
volume `$0.09/GiB/mo` with 1 TiB free. ZuCo is ~1k sentences, so each train run is
minutes, not hours.

| Item | Realistic |
|---|---|
| Preprocess (CPU, mostly download) | ~$0.10 |
| Stage 1 + Stage 2 + 2 ablations (A100) | ~$3–6 |
| All evals (A100, beam search) | ~$1–2 |
| Demo (A10G, scale-to-zero) | cents/hour only while open |
| **Total** | **well under $15** |

That headroom means: run every ablation 3× for variance, use all three v1 tasks, and
don't optimize for cost — optimize for getting clean results.

---

## 6. What to write up (the easy A)

1. **Method:** the two-stage diagram above; one paragraph each on contrastive alignment
   and LLM-prior decoding; one paragraph on the clinical-context LogitsProcessor.
2. **The honesty contribution:** a table with **EEG vs NOISE** for WER / BERTScore /
   BLEU, for full-model and ablations. The `run_eval` output is this table.
3. **Finding:** state the EEG−noise DELTA plainly. Whatever it is, that's the result.
   Cite Jo et al. (2024) as motivation for the noise control.
4. **Limits & next steps:** non-invasive EEG SNR ceiling; subject-dependence; the
   LLaMA-3 / invasive-electrode directions; why teacher-forced numbers mislead.
5. **Demo screenshot:** the EEG-vs-noise side-by-side is your money shot.

---

## 7. Known spots that may need a 5-minute fix (hand these to Claude Code)

- **`_mat_v1_to_records` field access** in `modal_app.py` — once real `.mat` files are
  present, a field name or array shape may differ slightly. Reference:
  NeuSpeech/EEG-To-Text `util/construct_dataset_mat_to_pickle_v1.py`.
- **OSF auto-download** folder-name filter — confirm against the live tree at
  `osf.io/q3zws/files`; manual upload always works.
- **Modal decorator versions** (`@modal.asgi_app`, `@modal.concurrent`) — these evolve;
  if `modal deploy` complains, check current Modal docs and adjust.
- **`transformers` `generate(inputs_embeds=...)`** for BART — pinned to 4.44.2 where it
  works; if you bump the version and generation breaks, that's the cause.

The `claude_code_prompt.md` in this folder is written to drive exactly this finishing +
debugging loop on your machine, where the data and live APIs actually are.
