# Bug Fixes During Development

## hf_evaluate / datasets version conflict
`evaluate==0.4.2` calls `DownloadConfig.use_auth_token` which was removed in
`datasets>=2.21`. Fix: replaced `hf_evaluate.load("wer")` etc. with direct calls
to `jiwer`, `sacrebleu`, and `bert_score` throughout `evaluate_model()`.

## starlette / Gradio 4.44.0 incompatibility
FastAPI was pulling in `starlette>=0.40` where `TemplateResponse` changed its
positional signature. Fix: pin `starlette>=0.37.2,<0.40.0` and `fastapi==0.111.0`
in the Modal image; use `gr.mount_gradio_app(FastAPI(), demo, path="/")`.

## ZuCo .mat field layout mismatch
The scaffold assumed nested `word.word_level_EEG.GD.GD_t1` but real ZuCo v1
stores bands flat on the word struct: `word.GD_t1`. Fixed `_mat_v1_to_records`.
