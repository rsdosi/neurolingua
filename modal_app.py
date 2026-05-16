"""
NeuroLingua — Modal orchestration.

Everything heavy runs in the cloud; your laptop only submits jobs.

Typical session (see PLAN.md for the full runbook):

  modal setup                                   # one time
  modal run modal_app.py::smoke                 # ~1 min: proves the pipeline runs (synthetic data)
  modal run modal_app.py::preprocess --task task2-NR
  modal run modal_app.py::train_stage1
  modal run modal_app.py::train_stage2
  modal run modal_app.py::run_eval
  modal deploy modal_app.py                      # serves the Gradio demo

GPU + storage cost for this whole project is single-digit dollars; your $100
leaves room to run every ablation many times.
"""

import os
import modal

app = modal.App("neurolingua")

# Persistent storage: raw .mat, preprocessed pickles, and checkpoints all live here
# and survive between runs. Free up to 1 TiB.
vol = modal.Volume.from_name("neurolingua-data", create_if_missing=True)
DATA = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.4.0",
        "transformers==4.44.2",
        "evaluate==0.4.2",
        "jiwer==3.0.4",          # WER backend
        "sacrebleu==2.4.2",
        "bert-score==0.3.13",    # semantic similarity (proposal: 'semantic similarity metrics')
        "scipy==1.13.1",         # ZuCo v1 .mat parsing
        "h5py==3.11.0",          # ZuCo v2 .mat parsing (if you ever use it)
        "numpy==1.26.4",
        "tqdm",
        "requests",              # OSF API downloader
        "gradio==4.44.0",
        "fastapi==0.111.0",           # pin so pip resolves starlette within gradio's range
        "starlette>=0.37.2,<0.40.0",  # gradio 4.44 TemplateResponse uses old positional API
    )
    # ships neurolingua.py into the container; keep both files in the same folder
    .add_local_python_source("neurolingua")
)

# valid ZuCo v1 tasks (small, scipy-parseable). Avoid ZuCo v2 task1-NR: single 62 GB file.
V1_TASKS = {"task1-SR", "task2-NR", "task3-TSR"}
OSF_V1_NODE = "q3zws"


# ----------------------------------------------------------------------------- 
# DATA: download (best-effort) + .mat -> pickle preprocessing
# -----------------------------------------------------------------------------
def _osf_walk_and_download(node, name_filter, dest_dir):
    """Best-effort recursive OSF download via the public API. Pulls every *.mat
    under any folder whose name contains `name_filter`. OSF folder naming is not
    perfectly predictable, so if this grabs nothing, use the manual path in PLAN.md
    (download the task's 'Matlab_files' zip from the OSF web UI, then
    `modal volume put neurolingua-data ./Matlab_files /raw/<task>/Matlab_files`)."""
    import requests
    os.makedirs(dest_dir, exist_ok=True)
    headers = {"Accept": "application/vnd.api+json"}
    root = f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/"
    got = 0

    def list_dir(url):
        out = []
        while url:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            j = r.json()
            out.extend(j["data"])
            url = j["links"].get("next")
        return out

    def _matches(name):
        # word-based: every token in the filter must appear in the folder name.
        # handles "task2 - NR" matching filter "task2 NR".
        tokens = name_filter.lower().split()
        n = name.lower()
        return all(t in n for t in tokens)

    def recurse(url, inside_target):
        nonlocal got
        for item in list_dir(url):
            attrs = item["attributes"]
            kind, name = attrs["kind"], attrs["name"]
            if kind == "folder":
                child = item["relationships"]["files"]["links"]["related"]["href"]
                recurse(child, inside_target or _matches(name))
            elif kind == "file" and name.endswith(".mat") and inside_target:
                path = os.path.join(dest_dir, name)
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    got += 1; continue
                dl = item["links"]["download"]
                print(f"  downloading {name} ...")
                with requests.get(dl, stream=True, timeout=600) as resp:
                    resp.raise_for_status()
                    with open(path, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                got += 1

    recurse(root, False)
    print(f"[osf] downloaded/verified {got} .mat files into {dest_dir}")
    return got


def _mat_v1_to_records(mat_path, eeg_type="GD", bands=None):
    """Parse one ZuCo v1 subject .mat into the dict format neurolingua.ZuCoDataset
    expects: [{'content': str, 'word': [{'word_level_EEG': {eeg_type: {eeg_type+band: arr}}}]}].

    NOTE: This is the single most likely spot to need a small tweak once real .mat
    files are present (field names / array shapes vary subtly). The canonical
    reference if anything mismatches is NeuSpeech/EEG-To-Text
    util/construct_dataset_mat_to_pickle_v1.py."""
    import numpy as np
    import scipy.io as sio
    if bands is None:
        bands = ["_t1", "_t2", "_a1", "_a2", "_b1", "_b2", "_g1", "_g2"]

    try:
        mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    except Exception as e:
        print(f"  [skip] {os.path.basename(mat_path)}: load error: {e}")
        return []
    if "sentenceData" not in mat:
        return []   # raw session / ET / wordbounds file — not what we need
    data = mat["sentenceData"]
    records = []
    for sent in np.atleast_1d(data):
        content = getattr(sent, "content", None)
        words_raw = getattr(sent, "word", None)
        if content is None or words_raw is None:
            continue
        try:
            content = str(content)
        except Exception:
            continue
        N_CH = 105  # ZuCo v1: 105 electrodes per band
        word_list = []
        for w in np.atleast_1d(words_raw):
            # ZuCo v1 flat layout: GD_t1, GD_a1 ... are direct word attributes.
            # Unfixated words have scalar 0 instead of a (105,) array — fill zeros.
            band_dict = {}
            for b in bands:
                raw = getattr(w, eeg_type + b, None)
                if raw is None:
                    arr = np.zeros(N_CH, dtype=np.float32)
                else:
                    arr = np.asarray(raw).astype(np.float32).flatten()
                    if len(arr) != N_CH:
                        arr = np.zeros(N_CH, dtype=np.float32)
                band_dict[eeg_type + b] = arr
            # Keep nested-dict format ZuCoDataset._word_vec expects
            word_list.append({"content": str(getattr(w, "content", "")),
                              "word_level_EEG": {eeg_type: band_dict}})
        if word_list:
            records.append({"content": content, "word": word_list})
    return records


@app.function(image=image, volumes={DATA: vol}, timeout=60 * 60 * 3,
              cpu=4.0, memory=16384)
def preprocess(task: str = "task2-NR", try_osf_download: bool = True):
    """Download (if needed) and convert ZuCo v1 .mat -> a single pickle on the volume."""
    import glob as _glob
    import pickle
    assert task in V1_TASKS, f"use one of {V1_TASKS} (v2 task1-NR is 62 GB — avoid)"

    raw_dir = f"{DATA}/raw/{task}/Matlab_files"
    out_pkl = f"{DATA}/pickle/{task}.pkl"
    os.makedirs(os.path.dirname(out_pkl), exist_ok=True)

    mats = _glob.glob(os.path.join(raw_dir, "*.mat"))
    if not mats and try_osf_download:
        print(f"[preprocess] no .mat in {raw_dir}; attempting OSF download "
              f"(node {OSF_V1_NODE}, filter '{task}')")
        _osf_walk_and_download(OSF_V1_NODE, task.replace("-", " "), raw_dir)
        mats = _glob.glob(os.path.join(raw_dir, "*.mat"))

    if not mats:
        raise RuntimeError(
            f"No .mat files at {raw_dir}. Manual path:\n"
            f"  1) download the '{task}' Matlab_files folder from https://osf.io/{OSF_V1_NODE}/files/\n"
            f"  2) modal volume put neurolingua-data ./Matlab_files /raw/{task}/Matlab_files\n"
            f"  3) re-run preprocess")

    all_records = {}
    for m in sorted(mats):
        recs = _mat_v1_to_records(m)
        if not recs:
            continue   # raw session / ET / wordbounds file — skip
        subj = os.path.basename(m).replace("results", "").split(".")[0].strip("_").strip()
        # merge if the same subject was split across files (rare)
        all_records.setdefault(subj, []).extend(recs)
        print(f"  {subj}: {len(recs)} sentences ({os.path.basename(m)})")
    with open(out_pkl, "wb") as f:
        pickle.dump(all_records, f)
    vol.commit()
    total = sum(len(v) for v in all_records.values())
    print(f"[preprocess] wrote {out_pkl}  ({total} sentences across {len(all_records)} subjects)")


def _pickle_paths(tasks):
    return [f"{DATA}/pickle/{t}.pkl" for t in tasks]


# ----------------------------------------------------------------------------- 
# TRAINING
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A100", volumes={DATA: vol}, timeout=60 * 60 * 2)
def train_stage1(tasks: str = "task2-NR", epochs: int = 40, batch_size: int = 32):
    import neurolingua as nl
    from transformers import BartTokenizer
    device = "cuda"
    tok = BartTokenizer.from_pretrained(nl.BART_NAME)
    loaders, _ = nl.make_loaders(_pickle_paths(tasks.split(",")), tok,
                                 batch_size=batch_size, input_mode="eeg")
    nl.train_contrastive(loaders, device, epochs=epochs, out_path=f"{DATA}/ckpt/stage1.pt")
    vol.commit()


@app.function(image=image, gpu="A100", volumes={DATA: vol}, timeout=60 * 60 * 2)
def train_stage2(tasks: str = "task2-NR", epochs: int = 30, batch_size: int = 32,
                 use_contrastive: bool = True, use_encoder: bool = True):
    """use_encoder=False reproduces the 'naive' ablation; use_contrastive=False
    skips Stage-1 transfer (your with/without-contrastive ablation)."""
    import neurolingua as nl
    from transformers import BartTokenizer
    device = "cuda"
    tok = BartTokenizer.from_pretrained(nl.BART_NAME)
    loaders, _ = nl.make_loaders(_pickle_paths(tasks.split(",")), tok,
                                 batch_size=batch_size, input_mode="eeg")
    s1 = f"{DATA}/ckpt/stage1.pt" if use_contrastive else None
    tag = f"{'enc' if use_encoder else 'naive'}_{'c' if use_contrastive else 'noc'}"
    nl.train_decoder(loaders, device, epochs=epochs, use_encoder=use_encoder,
                     stage1_ckpt=s1, out_path=f"{DATA}/ckpt/stage2_{tag}.pt")
    vol.commit()


# ----------------------------------------------------------------------------- 
# EVALUATION (free-running generation + noise control)
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A100", volumes={DATA: vol}, timeout=60 * 60)
def run_eval(tasks: str = "task2-NR", ckpt: str = "stage2_enc_c",
             use_clinical: bool = False, batch_size: int = 16):
    import json
    import neurolingua as nl
    from transformers import BartTokenizer
    device = "cuda"
    tok = BartTokenizer.from_pretrained(nl.BART_NAME)
    paths = _pickle_paths(tasks.split(","))
    l_eeg, _ = nl.make_loaders(paths, tok, batch_size=batch_size, input_mode="eeg")
    l_noise, _ = nl.make_loaders(paths, tok, batch_size=batch_size, input_mode="noise")
    res = nl.evaluate_model(f"{DATA}/ckpt/{ckpt}.pt", l_eeg, l_noise, tok, device,
                            use_clinical=use_clinical)
    out = f"{DATA}/results/{ckpt}{'_clin' if use_clinical else ''}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    print("\n================ HONEST RESULTS ================")
    print(f"EEG    : WER={res['eeg']['wer']:.3f}  BLEU={res['eeg']['bleu']:.2f}  BERTScore-F1={res['eeg']['bertscore_f1']:.3f}")
    print(f"NOISE  : WER={res['noise']['wer']:.3f}  BLEU={res['noise']['bleu']:.2f}  BERTScore-F1={res['noise']['bertscore_f1']:.3f}")
    print(f"DELTA  : WER improvement over noise = {res['delta']['wer_improvement_over_noise']:.3f}")
    print(f"         BERTScore gain over noise  = {res['delta']['bertscore_gain_over_noise']:.3f}")
    print("If DELTA ~ 0, the model is decoding the language prior, not the EEG.")
    print("================================================\n")
    for ref, pred in res["eeg"]["examples"]:
        print(f"  REF : {ref}\n  EEG : {pred}\n")


# ----------------------------------------------------------------------------- 
# DEMO (served Gradio app)
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A10G", volumes={DATA: vol}, max_containers=1,
              scaledown_window=300)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def serve():
    import gradio as gr
    from fastapi import FastAPI
    import neurolingua as nl
    web = FastAPI()
    demo = nl.build_gradio_demo(f"{DATA}/ckpt/stage2_enc_c.pt",
                                _pickle_paths(["task2-NR"]), device="cuda")
    demo.queue()
    return gr.mount_gradio_app(web, demo, path="/")


# -----------------------------------------------------------------------------
# DEBUG — inspect one results .mat file to find the actual struct key name
# -----------------------------------------------------------------------------
@app.function(image=image, volumes={DATA: vol}, timeout=60 * 10, cpu=2.0, memory=8192)
def debug_mat():
    import glob, scipy.io as sio, numpy as np, os
    files = sorted(glob.glob("/data/raw/task2-NR/Matlab_files/results*.mat"))
    print(f"Found {len(files)} results*.mat files")
    for f in files[:1]:
        print(f"\n--- {os.path.basename(f)} ---")
        try:
            mat = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
            sent_arr = mat["sentenceData"]
            sent = np.atleast_1d(sent_arr)[0]
            print("Sentence attrs:", [a for a in dir(sent) if not a.startswith("_")])
            words = np.atleast_1d(sent.word)
            print(f"\nSentence content: {sent.content!r}")
            print(f"Number of words: {len(words)}")
            w = words[0]
            print(f"\nWord attrs:", [a for a in dir(w) if not a.startswith("_")])
            # Check word_level_EEG
            if hasattr(w, "word_level_EEG"):
                wle = w.word_level_EEG
                print("word_level_EEG attrs:", [a for a in dir(wle) if not a.startswith("_")])
                if hasattr(wle, "GD"):
                    gd = wle.GD
                    print("GD attrs:", [a for a in dir(gd) if not a.startswith("_")])
                    if hasattr(gd, "GD_t1"):
                        print("GD_t1 shape:", np.asarray(gd.GD_t1).shape)
            # Find channel count from first valid (fixated) word
            for wi, ww in enumerate(words):
                a = getattr(ww, "GD_t1", None)
                if a is not None:
                    arr = np.asarray(a).flatten()
                    print(f"Word[{wi}] GD_t1 shape: {arr.shape}, dtype: {arr.dtype}")
                    if len(arr) > 1:
                        print(f"  -> channel count = {len(arr)}")
                        break
        except Exception as e:
            import traceback; traceback.print_exc()


# -----------------------------------------------------------------------------
# SMOKE TEST — run the entire pipeline on synthetic data, no download, ~1 minute.
# Run this FIRST so plumbing bugs surface before you spend time on real data.
# -----------------------------------------------------------------------------
@app.function(image=image, gpu="A10G", volumes={DATA: vol}, timeout=60 * 30)
def smoke():
    import neurolingua as nl
    from transformers import BartTokenizer
    device = "cuda"
    tok = BartTokenizer.from_pretrained(nl.BART_NAME)
    l_eeg, _ = nl.make_loaders([], tok, batch_size=16, input_mode="eeg", synthetic=True)
    l_noise, _ = nl.make_loaders([], tok, batch_size=16, input_mode="noise", synthetic=True)
    print(">>> Stage 1 (contrastive) smoke")
    nl.train_contrastive(l_eeg, device, epochs=2, out_path=f"{DATA}/ckpt/smoke_s1.pt")
    print(">>> Stage 2 (decoder) smoke")
    nl.train_decoder(l_eeg, device, epochs=2, use_encoder=True,
                     stage1_ckpt=f"{DATA}/ckpt/smoke_s1.pt",
                     out_path=f"{DATA}/ckpt/smoke_s2.pt")
    print(">>> Eval smoke (EEG vs noise)")
    res = nl.evaluate_model(f"{DATA}/ckpt/smoke_s2.pt", l_eeg, l_noise, tok, device)
    vol.commit()
    print("SMOKE OK. EEG WER:", res["eeg"]["wer"], "| NOISE WER:", res["noise"]["wer"])
    print("(values are meaningless on synthetic data — this only proves the pipeline runs)")
