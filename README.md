# NeuroLingua — Decoding Language from Non-Invasive EEG (and Testing Whether It Actually Works)

> **CS 153 — The One-Person Frontier Lab.** A two-stage EEG→language pipeline built on
> Modal, with a rigorous evaluation that asks the question most EEG-to-text work skips:
> *is the model decoding the brain, or is the language model just writing plausible
> sentences?*

**Author:** [TODO: your name] · **Track:** Research (Domain-Specific: healthcare/BCI)  
**Demo video:** [TODO: add link after recording] · **Live demo:** https://rsdosi--neurolingua-serve.modal.run

---

<!-- ============================================================
  TODO — fill these in before final submission:
  1. Author name (two places above and in LICENSE)
  2. Demo video link
  3. Compute cost: approximate A100/A10G GPU-hours and total Modal spend
  4. §8 AI disclosure: adjust the final sentence to match your actual usage
  5. §7: if you copied any single function near-verbatim, name it
  ============================================================ -->

---

## 1. Problem & Motivation

People with severe motor impairment — late-stage ALS, locked-in syndrome, brainstem
stroke — can lose all reliable means of communication while remaining cognitively
intact. Invasive brain–computer interfaces (implanted electrodes) have shown remarkable
recent decoding results, but surgery is high-risk, expensive, and inaccessible to most
patients. **Non-invasive EEG** (a cap of scalp electrodes) is cheap, safe, and clinically
deployable — so the prize is obvious: decode intended language from EEG with no surgery.

The bottleneck is signal quality. Scalp EEG has low spatial resolution and a poor
signal-to-noise ratio. The dominant idea in recent literature is to lean on a large
language model as a *prior*: even a weak brain signal might be enough to steer a fluent
language model toward the right sentence. NeuroLingua implements that idea **and**
subjects it to the honest test it usually escapes.

## 2. Insight & Approach

The core insight that shaped this project: a 2024 analysis (*"Are EEG-to-Text Models
Working?"*, Jo et al., arXiv:2405.06459) showed that the strong numbers reported across
this subfield were inflated by **implicit teacher-forcing during evaluation** — the model
saw the ground-truth previous token at every step. With honest free-running generation
and a **pure-noise control** (replace the EEG with `N(0,1)`), models score about the same
on noise as on real EEG. Much of the apparent "decoding" was the language model
hallucinating fluent text.

So NeuroLingua's contribution is not a new SOTA accuracy number — it is a
**faithfully reproduced pipeline plus an honest evaluation harness** that isolates the
language prior from any real EEG contribution, with a noise control and a
no-teacher-forcing protocol baked in by default. **If the delta between EEG and noise is
near zero, that is the result, not a failure to optimize.**

## 3. Architecture

```
Stage 1  CONTRASTIVE ALIGNMENT
   word-level EEG (L×840) ─► Transformer encoder (6-layer, d=840) ─► pool ─► proj(840→768)
                                                                          │  InfoNCE / CLIP-style
   sentence text ─► frozen BERT-base ─► pooled (768) ──────────────────────┘
   → trains the EEG encoder toward a language-aligned embedding space

Stage 2  LLM-PRIOR DECODING
   word-level EEG (L×840) ─► [Stage-1 encoder, transplanted] ─► proj(840→1024)
                                                              ─► BART-large (facebook/bart-large)
                                                              ─► free-running beam search (5 beams)
   + clinical-context module: a LogitsProcessor biasing toward a clinical lexicon
     and recent conversation history at inference time

EVALUATION  free-running generate · WER · BLEU · BERTScore-F1 · run on EEG and on N(0,1) NOISE
ABLATIONS   enc_c (full) · enc_noc (encoder, no Stage-1 transfer) · naive_noc (no encoder)
```

EEG features follow the ZuCo convention: each word → 105 electrodes × 8 frequency bands
= **840-d**, aggregated over the word's gaze-duration fixation window; sentences are
padded sequences of word vectors (max length 56). BART-large serves as the language prior;
its `inputs_embeds` conditioning path is the established interface in this literature.

## 4. Reproducibility

Everything runs on [Modal](https://modal.com). Raw ZuCo `.mat` files, preprocessed pickles,
and trained checkpoints persist on a Modal Volume and are never committed to this repo.

**Compute used:** [TODO: e.g. "Stage 1: ~10 min A100; Stage 2 × 3 runs: ~3 hr A100;
eval × 3 runs: ~1 hr A10G. Total Modal spend: ~$X."]

```bash
pip install modal && modal setup          # one-time auth

# 0) smoke test — proves the full pipeline on synthetic data (~1 min, no download)
modal run modal_app.py::smoke

# 1) download + preprocess ZuCo v1.0 task2-NR (OSF auto-download, or see modal_app.py for manual path)
modal run modal_app.py::preprocess --task task2-NR

# 2) Stage 1: contrastive alignment
modal run modal_app.py::train_stage1 --tasks task2-NR --epochs 40

# 3) Stage 2: full model + ablations
modal run modal_app.py::train_stage2 --tasks task2-NR --use-contrastive --use-encoder
modal run modal_app.py::train_stage2 --tasks task2-NR --no-use-contrastive --use-encoder
modal run modal_app.py::train_stage2 --tasks task2-NR --no-use-contrastive --no-use-encoder

# 4) honest eval (free-running generation + noise control)
modal run modal_app.py::run_eval --ckpt stage2_enc_c
modal run modal_app.py::run_eval --ckpt stage2_enc_c --use-clinical
modal run modal_app.py::run_eval --ckpt stage2_naive_noc

# 5) deploy the interactive demo
modal deploy modal_app.py
```

Data: ZuCo v1.0 — Hollenstein et al. (2018), `https://osf.io/q3zws/`.
Note: **Do NOT use ZuCo v2.0 `task1-NR`** — it is a single 62 GB file.

## 5. Results & Honest Evaluation

ZuCo v1.0 `task2-NR`, **3,525 usable sentence/subject instances** (12 subjects × ~300
sentences; 75 dropped for NaN EEG channels), held-out test split (~352 samples).
Generation is **free-running beam search (num_beams=5), never teacher-forced**.
The noise control replaces the EEG input with `N(0,1)` of identical shape.

| Model | Input | WER ↓ | BLEU ↑ | BERTScore-F1 ↑ |
|---|---|---|---|---|
| **Full** (Stage-1 + encoder + BART) | EEG | 1.037 | 0.10 | 0.833 |
| **Full** | Noise | 0.979 | 1.10 | 0.825 |
| *Δ (EEG − noise)* | | *−0.058* | *−1.00* | *+0.008* |
| **Full + clinical context** | EEG | 0.981 | 0.42 | 0.840 |
| **Full + clinical context** | Noise | 0.981 | 0.42 | 0.840 |
| *Δ (EEG − noise)* | | **0.000** | **0.000** | **0.000** |
| **Naive** (no encoder, no Stage-1) | EEG | 1.040 | 1.12 | 0.842 |
| **Naive** | Noise | 1.001 | 1.46 | 0.850 |
| *Δ (EEG − noise)* | | *−0.039* | *−0.34* | *−0.008* |

**Finding: the EEG-minus-noise delta is within run-to-run noise across every
configuration.** The pipeline reconstructs fluent text from BART's language prior, not
from the brain signal — the honest, expected result for non-invasive EEG at this SNR and
data scale, consistent with Jo et al. (2024).

Failure analysis and things learned:
- The full model performs *no better* on real EEG than on noise (WER 1.037 vs 0.979).
  If anything the EEG slightly degrades the prior, consistent with it introducing noise
  rather than useful conditioning.
- The clinical-context module makes EEG and noise outputs **identical** (Δ = 0.000
  exactly): it operates as a pure language bias, completely input-agnostic.
- Stage-1 contrastive pretraining gave negligible benefit at this data scale
  (best dev loss 0.2389 with vs 0.2388 without — effectively identical).
- The naive baseline (no encoder) trained unstably and diverged after ~epoch 11,
  confirming that the transformer encoder is needed for stable optimization even though
  it does not enable genuine EEG decoding.
- WER ≈ 1.0 means essentially every word is wrong; the high BERTScore (~0.83) is a
  *floor* — any fluent English sentence scores similarly against any other — which is
  exactly why the noise control, not the absolute metric, is the meaningful comparison.

See [`results/summary.md`](results/summary.md) for the full result tables and per-example
outputs.

## 6. Limitations & Future Work

- **Signal ceiling.** Non-invasive scalp EEG at ZuCo's quality and scale appears
  insufficient to overcome the language prior. This is a property of the modality,
  not a bug to tune away.
- **Reading ≠ intent.** ZuCo records EEG during *reading* silent text; a clinical system
  needs *intended* or *imagined* language, a harder and differently-distributed signal.
- **Subject dependence & scale.** ~1k unique sentences, 12 subjects. Adding ZuCo v2.0's
  18 additional subjects is the obvious next data step.
- **Future directions:** invasive electrodes (where decoding demonstrably works), richer
  EEG tokenization (e.g. residual vector quantization), subject-adaptive calibration.

## 7. Attribution & Prior Work

This project **builds on existing open-source EEG-to-text research code**, with original
contributions layered on top. Borrowed/adapted vs. added:

**Adapted from prior work:**
- Model architecture — `BrainTranslator`, contrastive EEG–text encoder, naive baseline —
  is adapted from Wang & Ji (AAAI 2022), `https://github.com/MikeWangWZHL/EEG-To-Text`,
  and the corrected re-implementation by Jo et al. (2024),
  `https://github.com/NeuSpeech/EEG-To-Text`.
- ZuCo `.mat`→features preprocessing follows those repositories'
  `construct_dataset_mat_to_pickle` scripts and the 840-d gaze-duration feature
  convention from Hollenstein et al. (2018).
- The noise-control evaluation methodology is from Jo et al. (2024), arXiv:2405.06459.

**Original contributions in this repo:**
- End-to-end **Modal orchestration**: Docker image, persistent Volume, OSF auto-downloader,
  GPU training/eval jobs, served Gradio demo, synthetic smoke test.
- A self-contained **two-stage integration** wiring contrastive pretraining into the
  decoder via encoder weight transfer, plus the **ablation slate** across three variants.
- An **honest evaluation harness** that runs every checkpoint on EEG *and* on a matched
  noise control with free-running generation, reporting the EEG-minus-noise delta as the
  headline metric.
- The **clinical-context LogitsProcessor** and the **interactive verification demo**
  (Gradio, with Jaccard-overlap verdict banner).
- Debugging fixes for the `starlette`/Gradio 4.44 API incompatibility, the
  `hf_evaluate`/`datasets` version conflict, and the ZuCo flat-layout `.mat` field
  structure (different from the assumed nested struct).

[TODO: if you copied any single function largely verbatim, name it here explicitly.]

## 8. AI-Usage Disclosure

AI tools (Claude, Anthropic) were used substantially in this project: to scaffold the
Modal application structure and the model/eval/demo code, to identify the teacher-forcing
evaluation pitfall and design the noise-control harness, to debug runtime errors
(Starlette/Gradio version conflict, `hf_evaluate` API break, ZuCo `.mat` field layout),
and to draft this README. All AI-assisted code was reviewed, executed, and validated by
the author; every result in §5 is from the author's own Modal runs.
[TODO: adjust this sentence to precisely describe your own usage.]

## 9. References

- Hollenstein et al. (2018). *ZuCo, a simultaneous EEG and eye-tracking resource for
  natural sentence reading.* Scientific Data. https://osf.io/q3zws/
- Wang & Ji (2022). *Open Vocabulary EEG-To-Text Decoding and Zero-shot Sentence
  Sentiment Classification.* AAAI 2022. https://github.com/MikeWangWZHL/EEG-To-Text
- Jo et al. (2024). *Are EEG-to-Text Models Working?* arXiv:2405.06459.
  https://github.com/NeuSpeech/EEG-To-Text

## License

MIT — see [`LICENSE`](LICENSE). Note that ZuCo data and any adapted code carry their own
licenses; see the linked repositories and dataset.
