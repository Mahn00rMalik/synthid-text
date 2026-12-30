---
title: SynthID Text Playground
emoji: 💧
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: apache-2.0
---

# SynthID Text Playground

An interactive playground for [SynthID Text](https://github.com/Mahn00rMalik/synthid-text),
the tournament watermarking and detection scheme from the Nature paper
["Scalable watermarking for identifying large language model outputs"](https://doi.org/10.1038/s41586-024-08025-4)
(Dathathri et al., 2024).

Two tabs:

- **Generate & Detect** — watermark text sampled from GPT-2/Gemma 3 270M IT,
  compare it against an unwatermarked baseline generated with the same
  prompt and sampling settings, and run the Frequentist detector on both.
  Every watermarking and sampling parameter from the paper (`ngram_len`,
  `key`, `depth`, `context_history_size`, `num_leaves`,
  `skip_first_ngram_calls`, `top_k`, `temperature`, `top_p`) is exposed as a
  control, and generated tokens are color-highlighted by their detection
  g-value.
- **Dual-Key Speculative Decoding** — the same watermark, but applied through
  a draft+target speculative decoding engine with independent
  `key_draft`/`key_target` keys (`draft_len`), with tokens highlighted by
  origin (accepted draft / residual replacement / bonus) and the pooled
  dual-key p-value.

## What's vendored here

This Space vendors a subset of the
[`synthid-text`](https://github.com/Mahn00rMalik/synthid-text) package —
`hashing_function.py`, `logits_processing.py`, `synthid_mixin.py`,
`speculative_engine.py`, `detector_frequentist.py` — under `synthid_text/`,
so the Space has no JAX/Flax/optax/scikit-learn dependency. The trainable
**Bayesian detector** is not included; see the full repository for it.

## Deploying

1. Create a new [Hugging Face Space](https://huggingface.co/new-space) with
   the Gradio SDK.
2. Clone it locally and copy the contents of this `hf_space/` directory
   (`app.py`, `requirements.txt`, `README.md`, `synthid_text/`) into the
   Space repo's root.
3. Commit and push. The Space installs `requirements.txt` and runs
   `app.py` automatically.
4. Optional: `google/gemma-3-270m-it` is a gated model. To enable it, accept
   its license on the Hugging Face Hub and add an `HF_TOKEN` secret (with
   read access) in the Space's settings.

Runs on CPU; a GPU Space will be faster but isn't required for the default
GPT-2/DistilGPT-2 models.
