# NeuroLingua — Honest Evaluation Results

**Dataset:** ZuCo v1.0 task2-NR, 3,525 usable sentence/subject instances (12 subjects × ~300 sentences; 75 dropped for NaN EEG channels)  
**Evaluation:** Free-running beam search (num_beams=5), never teacher-forced.  
**Noise control:** EEG replaced by N(0,1) of identical shape — tests whether the model decodes EEG or just hallucinates fluent text via its language prior (Jo et al., arXiv:2405.06459).

---

## Results Table

| Model | Input | WER ↓ | BLEU ↑ | BERTScore-F1 ↑ |
|---|---|---|---|---|
| **stage2_enc_c** (full: Stage-1 + encoder + BART) | EEG | 1.037 | 0.10 | 0.833 |
| **stage2_enc_c** | Noise | 0.979 | 1.10 | 0.825 |
| *Delta (EEG − noise)* | | *−0.058* | *−1.00* | *+0.008* |
| | | | | |
| **stage2_enc_c + clinical** (clinical lexicon bias) | EEG | 0.981 | 0.42 | 0.840 |
| **stage2_enc_c + clinical** | Noise | 0.981 | 0.42 | 0.840 |
| *Delta (EEG − noise)* | | *0.000* | *0.000* | *0.000* |
| | | | | |
| **stage2_naive_noc** (naive: no encoder, no Stage-1) | EEG | 1.040 | 1.12 | 0.842 |
| **stage2_naive_noc** | Noise | 1.001 | 1.46 | 0.850 |
| *Delta (EEG − noise)* | | *−0.039* | *−0.34* | *−0.008* |

---

## Interpretation

**The EEG−noise delta is near zero across all models and metrics, confirming that the pipeline decodes the language model's prior, not the EEG signal.** The full model (enc_c) actually performs slightly *worse* on real EEG than on pure noise (WER 1.037 vs 0.979), consistent with EEG noise degrading BART's language prior rather than providing useful signal.

This is the honest, expected finding for non-invasive EEG at this SNR and dataset scale, consistent with Jo et al. (2024) who showed that prior "EEG-to-text" results were largely attributable to teacher-forced evaluation inflating performance. **Demonstrating this rigorously — with a free-running generation + noise control — is the scientific contribution.**

Key observations:
- **Clinical context module** drives delta to exactly 0.000 — it operates as a pure language-prior bias, completely input-agnostic.
- **Naive baseline** (no transformer encoder) shows similar delta, confirming that the encoder architecture does not help extract true EEG signal at this scale.
- **Example outputs** show the model generates the same sentence for many different ground-truth inputs — a clear signature of language prior collapse (e.g., "He was voted to five American Football League All-Star teams" regardless of input).
- Small positive BERTScore gain on EEG for enc_c (+0.008) is within run-to-run noise.

---

## Training Summary

| Model | Best dev loss | Checkpoint |
|---|---|---|
| Stage 1 (contrastive) | 3.208 (per batch) | stage1.pt |
| stage2_enc_c (full) | 0.2389 | stage2_enc_c.pt |
| stage2_enc_noc (encoder, no Stage-1) | 0.2388 | stage2_enc_noc.pt |
| stage2_naive_noc (naive) | 0.2420 | stage2_naive_noc.pt |

Note: enc_c and enc_noc have virtually identical best dev loss (0.2389 vs 0.2388), confirming Stage-1 contrastive pre-training provides negligible benefit on this dataset size.

---

## Demo

Live Gradio demo: **https://rsdosi--neurolingua-serve.modal.run**

The demo shows EEG decode vs. noise decode side-by-side with a Jaccard-overlap verdict banner, making the Delta≈0 finding immediately visible to a non-expert audience.

---

*Reference: Jo et al. (2024), "Are EEG-to-Text Models Working?", arXiv:2405.06459*
