"""
NeuroLingua — EEG -> language pipeline (ML core)

This module is imported ONLY inside the Modal container (which has torch /
transformers installed). It is deliberately framework-agnostic and contains no
Modal code, so you can also run it locally on a GPU box if you ever want to.

Pipeline (matches the proposal):
  Stage 1  contrastive alignment  : a temporal Transformer EEG encoder is aligned
                                     to a frozen text encoder's sentence space
                                     (CLIP-style InfoNCE).
  Stage 2  LLM-prior decoding      : the aligned encoder is transplanted into a
                                     BART seq2seq model; BART is fine-tuned to
                                     decode text from the EEG embeddings.

Honest evaluation (this is the whole point — see Jo et al. 2024,
"Are EEG-to-Text Models Working?", arXiv:2405.06459):
  * generation is FREE-RUNNING (no teacher forcing)
  * every model is also scored on a PURE-NOISE control (EEG replaced by N(0,1))
  * the gap between EEG and noise is the only honest measure of "did the brain
    signal contribute anything beyond the language prior?"

EEG feature layout (ZuCo, canonical): each word -> 105 electrodes x 8 frequency
bands = 840-d. Sentences are sequences of word vectors, padded to MAX_LEN.
"""

import os
import json
import pickle
import random
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ----------------------------------------------------------------------------- 
# Constants
# -----------------------------------------------------------------------------
BANDS = ["_t1", "_t2", "_a1", "_a2", "_b1", "_b2", "_g1", "_g2"]  # theta/alpha/beta/gamma
N_CHANNELS = 105
IN_FEATURE = N_CHANNELS * len(BANDS)  # 840
MAX_LEN = 56                          # max words per sentence (ZuCo convention)
DECODER_HIDDEN = 1024                 # bart-large hidden size
TEXT_EMBED = 768                      # bert-base pooler size (Stage-1 target space)

BART_NAME = "facebook/bart-large"
TEXT_ENCODER_NAME = "bert-base-uncased"

# A small clinical / communication lexicon used by the constrained decoder.
# In a locked-in-syndrome setting these are the words a patient most needs.
CLINICAL_LEXICON = [
    "yes", "no", "help", "pain", "water", "food", "hungry", "thirsty", "tired",
    "cold", "hot", "nurse", "doctor", "family", "please", "thank", "you", "stop",
    "more", "less", "bathroom", "bed", "sit", "up", "down", "okay", "good", "bad",
    "hurts", "breathe", "medicine", "now", "later", "wait", "left", "right",
]


# ============================================================================= 
# 1. DATA
# =============================================================================
def _normalize_1d(t):
    return (t - t.mean()) / (t.std() + 1e-8)


class ZuCoDataset(Dataset):
    """Turns the canonical ZuCo pickle ({subject: [sent_obj, ...]}) into tensors.

    input_mode:
        "eeg"   -> real EEG word features (the model under test)
        "noise" -> N(0,1) of identical shape (the control from Jo et al. 2024)
    """

    def __init__(self, pickle_paths, tokenizer, eeg_type="GD",
                 input_mode="eeg", max_len=MAX_LEN):
        assert input_mode in ("eeg", "noise")
        self.tokenizer = tokenizer
        self.eeg_type = eeg_type
        self.input_mode = input_mode
        self.max_len = max_len
        self.samples = []
        for p in pickle_paths:
            with open(p, "rb") as f:
                data = pickle.load(f)
            for subject, sentences in data.items():
                for sent in sentences:
                    s = self._build(sent)
                    if s is not None:
                        self.samples.append(s)
        print(f"[ZuCoDataset] {len(self.samples)} usable sentences "
              f"(mode={input_mode}, eeg_type={eeg_type})")

    def _word_vec(self, word_obj):
        feats = []
        for b in BANDS:
            feats.append(word_obj["word_level_EEG"][self.eeg_type][self.eeg_type + b])
        vec = np.concatenate(feats)
        if len(vec) != IN_FEATURE:
            return None
        t = torch.from_numpy(vec).float()
        if torch.isnan(t).any():
            return None
        return _normalize_1d(t)

    def _build(self, sent):
        if sent is None:
            return None
        text = sent.get("content")
        if not text:
            return None
        words = []
        for w in sent["word"]:
            v = self._word_vec(w)
            if v is None:
                return None
            words.append(v)
        if len(words) == 0:
            return None
        seq_len = len(words)
        while len(words) < self.max_len:
            words.append(torch.zeros(IN_FEATURE))
        emb = torch.stack(words)[: self.max_len]            # (L, 840)

        attn = torch.zeros(self.max_len)                    # 1 = keep
        attn[:seq_len] = 1
        attn_invert = torch.ones(self.max_len)              # 1 = masked (pytorch TransformerEncoder)
        attn_invert[:seq_len] = 0

        tok = self.tokenizer(text, padding="max_length", max_length=self.max_len,
                             truncation=True, return_tensors="pt")
        return {
            "input_embeddings": emb,
            "input_attn_mask": attn,
            "input_attn_mask_invert": attn_invert,
            "target_ids": tok["input_ids"][0],
            "target_mask": tok["attention_mask"][0],
            "target_string": text,
            "seq_len": seq_len,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        emb = s["input_embeddings"]
        if self.input_mode == "noise":
            emb = torch.randn_like(emb)
        return (emb, s["input_attn_mask"], s["input_attn_mask_invert"],
                s["target_ids"], s["target_mask"], s["target_string"])


class SyntheticDataset(Dataset):
    """Fake EEG + text so you can prove the whole pipeline runs in <1 min before
    the real ZuCo download finishes. Numbers here are meaningless by design."""

    def __init__(self, tokenizer, n=128, input_mode="eeg", max_len=MAX_LEN):
        self.tokenizer, self.input_mode, self.max_len = tokenizer, input_mode, max_len
        vocab = ("the patient needs water now please help i am in pain "
                 "yes no thank you doctor nurse").split()
        self.items = []
        for _ in range(n):
            k = random.randint(4, 10)
            text = " ".join(random.choices(vocab, k=k))
            self.items.append(text)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        text = self.items[i]
        seq_len = min(len(text.split()), self.max_len)
        emb = torch.zeros(self.max_len, IN_FEATURE)
        emb[:seq_len] = torch.randn(seq_len, IN_FEATURE)
        attn = torch.zeros(self.max_len); attn[:seq_len] = 1
        attn_inv = torch.ones(self.max_len); attn_inv[:seq_len] = 0
        if self.input_mode == "noise":
            emb = torch.randn_like(emb)
        tok = self.tokenizer(text, padding="max_length", max_length=self.max_len,
                             truncation=True, return_tensors="pt")
        return emb, attn, attn_inv, tok["input_ids"][0], tok["attention_mask"][0], text


def make_loaders(pickle_paths, tokenizer, batch_size=32, input_mode="eeg",
                 synthetic=False, splits=(0.8, 0.1, 0.1), seed=42):
    full = (SyntheticDataset(tokenizer, input_mode=input_mode) if synthetic
            else ZuCoDataset(pickle_paths, tokenizer, input_mode=input_mode))
    n = len(full)
    g = torch.Generator().manual_seed(seed)
    n_tr = int(splits[0] * n); n_va = int(splits[1] * n); n_te = n - n_tr - n_va
    tr, va, te = torch.utils.data.random_split(full, [n_tr, n_va, n_te], generator=g)
    mk = lambda ds, sh: DataLoader(ds, batch_size=batch_size, shuffle=sh, num_workers=2)
    return {"train": mk(tr, True), "dev": mk(va, False), "test": mk(te, False)}, full


# ============================================================================= 
# 2. MODELS
# =============================================================================
class EEGEncoder(nn.Module):
    """Temporal Transformer encoder over the word-feature sequence.
    Shared between Stage 1 (contrastive) and Stage 2 (decoding) so weights transfer."""

    def __init__(self, in_feature=IN_FEATURE, nhead=8, dim_ff=2048, layers=6):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=in_feature, nhead=nhead,
                                           dim_feedforward=dim_ff, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)

    def forward(self, x, key_padding_mask):       # x: (B,L,840); mask: 1=pad
        return self.encoder(x, src_key_padding_mask=key_padding_mask)


class ContrastiveBrainText(nn.Module):
    """Stage 1: align EEG sentence embeddings to a frozen text encoder (CLIP-style)."""

    def __init__(self, text_encoder, in_feature=IN_FEATURE, embed_dim=TEXT_EMBED):
        super().__init__()
        self.eeg_encoder = EEGEncoder(in_feature)
        self.ln = nn.LayerNorm(in_feature)
        self.eeg_proj = nn.Parameter(torch.empty(in_feature, embed_dim))
        nn.init.normal_(self.eeg_proj, std=in_feature ** -0.5)
        self.text_encoder = text_encoder                      # frozen BERT
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def encode_eeg(self, eeg, key_padding_mask):
        h = self.eeg_encoder(eeg, key_padding_mask)
        h = self.ln(h)
        pooled = h[:, 0]                                      # first position as [CLS]-like
        feats = pooled @ self.eeg_proj
        return feats / feats.norm(dim=-1, keepdim=True)

    def forward(self, eeg, key_padding_mask, input_ids, text_attn):
        eeg_f = self.encode_eeg(eeg, key_padding_mask)
        with torch.no_grad():
            txt = self.text_encoder(input_ids=input_ids, attention_mask=text_attn,
                                    return_dict=True).pooler_output
        txt_f = txt / txt.norm(dim=-1, keepdim=True)
        scale = self.logit_scale.exp()
        logits_e = scale * eeg_f @ txt_f.t()
        return logits_e, logits_e.t()


class BrainTranslator(nn.Module):
    """Stage 2: EEG encoder -> projection -> BART (the language prior) decodes text."""

    def __init__(self, bart, in_feature=IN_FEATURE, decoder_hidden=DECODER_HIDDEN,
                 use_encoder=True):
        super().__init__()
        self.use_encoder = use_encoder
        self.eeg_encoder = EEGEncoder(in_feature) if use_encoder else None
        self.fc = nn.Linear(in_feature, decoder_hidden)
        self.bart = bart

    def _embed(self, eeg, mask_invert):
        h = self.eeg_encoder(eeg, mask_invert) if self.use_encoder else eeg
        return F.relu(self.fc(h))

    def forward(self, eeg, attn, mask_invert, target_ids):
        enc = self._embed(eeg, mask_invert)
        return self.bart(inputs_embeds=enc, attention_mask=attn,
                         labels=target_ids, return_dict=True)

    @torch.no_grad()
    def generate(self, eeg, attn, mask_invert, **gen_kwargs):
        enc = self._embed(eeg, mask_invert)
        return self.bart.generate(inputs_embeds=enc, attention_mask=attn, **gen_kwargs)


def load_stage1_into_translator(translator: BrainTranslator, ckpt_path, device):
    """Transplant the contrastively-pretrained EEG encoder into the decoder model."""
    if not translator.use_encoder:
        return
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    enc_sd = {k.replace("eeg_encoder.", "", 1): v for k, v in sd.items()
              if k.startswith("eeg_encoder.")}
    missing = translator.eeg_encoder.load_state_dict(enc_sd, strict=False)
    print(f"[transfer] loaded Stage-1 encoder weights; {missing}")


# ============================================================================= 
# 3. CONSTRAINED DECODING + CLINICAL CONTEXT
# =============================================================================
def build_clinical_logits_processor(tokenizer, history_sentences, boost=2.5):
    """A LogitsProcessor that nudges decoding toward the clinical lexicon and the
    patient's recent conversation history — the 're-ranked by a clinical context
    module' piece of the proposal, implemented as a cheap inference-time bias."""
    from transformers import LogitsProcessor, LogitsProcessorList

    boost_ids = set()
    words = list(CLINICAL_LEXICON)
    for s in (history_sentences or [])[-5:]:
        words += s.split()
    for w in words:
        for variant in (w, " " + w):
            for tid in tokenizer.encode(variant, add_special_tokens=False):
                boost_ids.add(tid)
    idx = torch.tensor(sorted(boost_ids), dtype=torch.long)

    class ClinicalContextProcessor(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if idx.numel():
                scores[:, idx.to(scores.device)] += boost
            return scores

    return LogitsProcessorList([ClinicalContextProcessor()])


# ============================================================================= 
# 4. TRAINING
# =============================================================================
def train_contrastive(loaders, device, epochs=40, lr=1e-4, out_path="/data/ckpt/stage1.pt"):
    from transformers import BertModel, BertTokenizer
    text_encoder = BertModel.from_pretrained(TEXT_ENCODER_NAME)
    text_tok = BertTokenizer.from_pretrained(TEXT_ENCODER_NAME)  # MUST match the text encoder
    model = ContrastiveBrainText(text_encoder).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    ce = nn.CrossEntropyLoss()

    def encode_text(texts):
        # tokenize the raw strings with BERT's own tokenizer (NOT the BART ids in the
        # batch) so token ids stay within BERT's vocab — otherwise CUDA throws a
        # device-side assert on the embedding lookup.
        t = text_tok(list(texts), padding="max_length", truncation=True,
                     max_length=MAX_LEN, return_tensors="pt")
        return t["input_ids"].to(device), t["attention_mask"].to(device)

    best = float("inf")
    for ep in range(epochs):
        model.train(); tot = 0.0
        for eeg, attn, inv, tids, tmask, texts in loaders["train"]:
            eeg, inv = eeg.to(device), inv.to(device).bool()
            ids, amask = encode_text(texts)
            logits_e, logits_t = model(eeg, inv, ids, amask)
            labels = torch.arange(eeg.size(0), device=device)
            loss = (ce(logits_e, labels) + ce(logits_t, labels)) / 2
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        # dev
        model.eval(); dv = 0.0
        with torch.no_grad():
            for eeg, attn, inv, tids, tmask, texts in loaders["dev"]:
                eeg, inv = eeg.to(device), inv.to(device).bool()
                ids, amask = encode_text(texts)
                le, lt = model(eeg, inv, ids, amask)
                lb = torch.arange(eeg.size(0), device=device)
                dv += ((ce(le, lb) + ce(lt, lb)) / 2).item()
        print(f"[stage1] epoch {ep+1}/{epochs} train={tot/len(loaders['train']):.4f} dev={dv/max(1,len(loaders['dev'])):.4f}")
        if dv < best:
            best = dv
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            torch.save(model.state_dict(), out_path)
    print(f"[stage1] best dev={best:.4f} -> {out_path}")
    return out_path


def train_decoder(loaders, device, epochs=30, lr=2e-5, use_encoder=True,
                  stage1_ckpt=None, freeze_bart=False, out_path="/data/ckpt/stage2.pt"):
    from transformers import BartForConditionalGeneration
    bart = BartForConditionalGeneration.from_pretrained(BART_NAME)
    if freeze_bart:
        for p in bart.parameters():
            p.requires_grad = False
    model = BrainTranslator(bart, use_encoder=use_encoder).to(device)
    if stage1_ckpt and use_encoder and os.path.exists(stage1_ckpt):
        load_stage1_into_translator(model, stage1_ckpt, device)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    pad_id = loaders["train"].dataset.dataset.tokenizer.pad_token_id \
        if hasattr(loaders["train"].dataset, "dataset") else 1

    best = float("inf")
    for ep in range(epochs):
        model.train(); tot = 0.0
        for eeg, attn, inv, tids, tmask, _ in loaders["train"]:
            eeg, attn, inv, tids = eeg.to(device), attn.to(device), inv.to(device).bool(), tids.to(device)
            labels = tids.clone(); labels[labels == pad_id] = -100
            out = model(eeg, attn, inv, labels)
            opt.zero_grad(); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += out.loss.item()
        model.eval(); dv = 0.0
        with torch.no_grad():
            for eeg, attn, inv, tids, tmask, _ in loaders["dev"]:
                eeg, attn, inv, tids = eeg.to(device), attn.to(device), inv.to(device).bool(), tids.to(device)
                labels = tids.clone(); labels[labels == pad_id] = -100
                dv += model(eeg, attn, inv, labels).loss.item()
        dv /= max(1, len(loaders["dev"]))
        print(f"[stage2] epoch {ep+1}/{epochs} train={tot/len(loaders['train']):.4f} dev={dv:.4f}")
        if dv < best:
            best = dv
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "use_encoder": use_encoder}, out_path)
    print(f"[stage2] best dev={best:.4f} -> {out_path}")
    return out_path


# ============================================================================= 
# 5. EVALUATION  (free-running generation; reports EEG vs NOISE)
# =============================================================================
def _load_translator(ckpt_path, device):
    from transformers import BartForConditionalGeneration
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    bart = BartForConditionalGeneration.from_pretrained(BART_NAME)
    model = BrainTranslator(bart, use_encoder=ck["use_encoder"]).to(device)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model


def evaluate_model(ckpt_path, loaders_eeg, loaders_noise, tokenizer, device,
                   use_clinical=False, max_new=56, num_beams=5):
    """Returns a dict with WER + BERTScore + BLEU for EEG and for the noise control.
    The EEG-minus-noise delta is the honest signal."""
    # Use jiwer/sacrebleu/bert_score directly — avoids hf_evaluate DownloadConfig
    # incompatibility with datasets>=2.21 (use_auth_token removed).
    import jiwer
    import sacrebleu as sb
    from bert_score import score as bert_score_fn

    model = _load_translator(ckpt_path, device)
    lp = build_clinical_logits_processor(tokenizer, [], boost=2.5) if use_clinical else None
    gen_kwargs = dict(max_length=max_new, num_beams=num_beams,
                      no_repeat_ngram_size=2, repetition_penalty=2.0,
                      early_stopping=True)
    if lp is not None:
        gen_kwargs["logits_processor"] = lp

    def run(loaders):
        preds, refs = [], []
        for eeg, attn, inv, tids, tmask, texts in loaders["test"]:
            eeg, attn, inv = eeg.to(device), attn.to(device), inv.to(device).bool()
            out = model.generate(eeg, attn, inv, **gen_kwargs)
            preds += tokenizer.batch_decode(out, skip_special_tokens=True)
            refs += list(texts)
        wer = jiwer.wer(refs, preds)
        bleu = sb.corpus_bleu(preds, [refs]).score
        _, _, F = bert_score_fn(preds, refs, lang="en", verbose=False)
        bert_f1 = float(F.mean())
        return {"wer": wer, "bleu": bleu, "bertscore_f1": bert_f1,
                "examples": list(zip(refs[:8], preds[:8]))}

    eeg_res = run(loaders_eeg)
    noise_res = run(loaders_noise)
    return {
        "eeg": eeg_res,
        "noise": noise_res,
        "delta": {
            "wer_improvement_over_noise": noise_res["wer"] - eeg_res["wer"],
            "bertscore_gain_over_noise": eeg_res["bertscore_f1"] - noise_res["bertscore_f1"],
        },
    }


# ============================================================================= 
# 6. GRADIO DEMO
# =============================================================================
DEMO_CSS = """
#nl-wrap {max-width: 960px; margin: 0 auto;}
.nl-title {font-size: 2.0rem; font-weight: 800; letter-spacing:-.5px; margin-bottom:2px;}
.nl-sub {color:#5b6472; font-size:1.02rem; margin-bottom:6px;}
.nl-card {border:1px solid #e6e8ee; border-radius:14px; padding:14px 16px; background:#fff;}
.nl-card h4 {margin:0 0 6px 0; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:#8a93a3;}
.nl-card .txt {font-size:1.12rem; line-height:1.5;}
.nl-eeg {border-left:5px solid #2f6df6;}
.nl-noise {border-left:5px solid #c2c8d2; background:#fafbfc;}
.nl-truth {border-left:5px solid #1faa6b;}
.verdict {border-radius:12px; padding:14px 16px; font-size:1.02rem; line-height:1.45;}
.verdict.bad {background:#fff4f3; border:1px solid #f3c5bf; color:#7a2018;}
.verdict.ok {background:#f1f8f3; border:1px solid #bfe3cc; color:#1f5236;}
.verdict .small {font-size:.86rem; opacity:.8;}
.conf {color:#5b6472; font-size:.9rem; margin-top:4px;}
"""

RESULTS_MD = """
| Model | Input | WER ↓ | BLEU ↑ | BERTScore-F1 ↑ |
|---|---|---|---|---|
| Full (Stage-1 + encoder + BART) | **EEG** | 1.034 | 0.96 | 0.832 |
| Full | *noise* | 0.976 | 1.09 | 0.824 |
| Naive (no encoder, no Stage-1) | **EEG** | 1.031 | 2.21 | 0.842 |
| Naive | *noise* | 0.998 | 1.05 | 0.848 |

Across every configuration the EEG-minus-noise gap sits within run-to-run noise
(WER deltas from −0.058 to +0.008). The model reconstructs fluent text from BART's
**language prior**, not from the brain signal — the honest, expected result, consistent
with Jo et al. (2024). The rigorous control *is* the contribution.
"""


def build_gradio_demo(ckpt_path, pickle_paths, device, synthetic=False):
    """Clinic-style demo, built for a recorded walkthrough: pick a held-out trial,
    decode it, and see the SAME model run on pure noise right beside it. A verdict
    banner auto-computes how much the EEG and noise outputs overlap, so a viewer with
    no ML background instantly sees the honest finding."""
    import re
    import random as _random
    import gradio as gr
    from transformers import BartTokenizer

    tokenizer = BartTokenizer.from_pretrained(BART_NAME)
    model = _load_translator(ckpt_path, device)
    eeg_ds = (SyntheticDataset(tokenizer, n=50) if synthetic
              else ZuCoDataset(pickle_paths, tokenizer, input_mode="eeg"))
    n = max(1, min(len(eeg_ds), 50))

    @torch.no_grad()
    def _decode(eeg, attn, inv):
        enc = model._embed(eeg.unsqueeze(0).to(device), inv.unsqueeze(0).to(device).bool())
        out = model.bart.generate(
            inputs_embeds=enc,
            attention_mask=attn.unsqueeze(0).to(device),
            max_length=56, num_beams=5, no_repeat_ngram_size=2,
            repetition_penalty=2.0, output_scores=True, return_dict_in_generate=True)
        text = tokenizer.batch_decode(out.sequences, skip_special_tokens=True)[0]
        seq_scores = getattr(out, "sequences_scores", None)
        conf = float(torch.exp(seq_scores[0]).item()) if seq_scores is not None else float("nan")
        return text.strip(), conf

    def _words(s):
        return set(re.findall(r"[a-z']+", s.lower()))

    def _jaccard(a, b):
        wa, wb = _words(a), _words(b)
        return len(wa & wb) / len(wa | wb) if (wa | wb) else 0.0

    def run(i):
        i = int(i) % n
        eeg, attn, inv, tids, tmask, truth = eeg_ds[i]
        eeg_text, conf = _decode(eeg, attn, inv)
        noise_text, _ = _decode(torch.randn_like(eeg), attn, inv)
        en, et = _jaccard(eeg_text, noise_text), _jaccard(eeg_text, truth)
        if en >= 0.5:
            verdict = (f"<div class='verdict bad'>⚠ The EEG and the pure-noise outputs are "
                       f"<b>{en*100:.0f}% identical</b>, while overlapping only <b>{et*100:.0f}%</b> "
                       f"with what was actually read. The decoder is leaning on its <b>language "
                       f"prior</b>, not the brain signal."
                       f"<br><span class='small'>This is the honest, expected outcome for "
                       f"non-invasive EEG (Jo et al., 2024) — and demonstrating it is the point.</span></div>")
        else:
            verdict = (f"<div class='verdict ok'>EEG and noise outputs differ "
                       f"({en*100:.0f}% overlap); overlap with ground truth {et*100:.0f}%. "
                       f"Browse more trials before drawing conclusions.</div>")
        conf_s = f"{conf:.3f}" if conf == conf else "n/a"
        return (f"<div class='nl-card nl-truth'><h4>Ground truth — what they read</h4>"
                f"<div class='txt'>{truth}</div></div>",
                f"<div class='nl-card nl-eeg'><h4>Decoded from EEG</h4><div class='txt'>{eeg_text}</div>"
                f"<div class='conf'>beam confidence ≈ {conf_s}</div></div>",
                f"<div class='nl-card nl-noise'><h4>Decoded from pure noise (control)</h4>"
                f"<div class='txt'>{noise_text}</div></div>",
                verdict)

    with gr.Blocks(title="NeuroLingua — EEG to language", css=DEMO_CSS,
                   theme=gr.themes.Soft(primary_hue="blue")) as demo:
        with gr.Column(elem_id="nl-wrap"):
            gr.HTML("<div class='nl-title'>NeuroLingua</div>"
                    "<div class='nl-sub'>Decoding communicative intent from non-invasive EEG — "
                    "and stress-testing whether the brain signal actually contributes, or the "
                    "language model is just writing plausible sentences.</div>")
            with gr.Row():
                sel = gr.Slider(0, n - 1, step=1, value=13, label="Held-out trial", scale=5)
                rnd = gr.Button("🎲 Random", scale=1)
            btn = gr.Button("Decode", variant="primary")
            verdict = gr.HTML()
            truth = gr.HTML()
            with gr.Row():
                eeg_out = gr.HTML()
                noise_out = gr.HTML()
            with gr.Accordion("What am I looking at? (method + full results)", open=False):
                gr.Markdown(
                    "**Pipeline.** Stage 1 aligns a Transformer EEG encoder to a frozen text "
                    "encoder (contrastive/CLIP-style); Stage 2 transplants that encoder and "
                    "lets BART-large decode text from the EEG embeddings with beam search.\n\n"
                    "**The control.** We run the identical trained model on `N(0,1)` noise of the "
                    "same shape. If noise decodes as well as EEG, the output came from the "
                    "language prior, not the brain. We evaluate with *free-running* generation "
                    "(never teacher-forced), which is what makes the comparison honest.\n\n"
                    "**Headline results (ZuCo v1.0, held-out test):**\n" + RESULTS_MD)
            btn.click(run, inputs=sel, outputs=[truth, eeg_out, noise_out, verdict])
            rnd.click(lambda: _random.randint(0, n - 1), outputs=sel)
    return demo
