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

An interactive playground for SynthID Text, the tournament watermarking and
detection scheme for LLM-generated text introduced by Google DeepMind in the
Nature paper
["Scalable watermarking for identifying large language model outputs"](https://doi.org/10.1038/s41586-024-08025-4)
(Dathathri et al., 2024), building on their original open-source
implementation at
[google-deepmind/synthid-text](https://github.com/google-deepmind/synthid-text).

Three tabs:

- **Generate & Detect** — watermark text sampled from GPT-2/DistilGPT-2/
  GPT-2-medium, compare it against an unwatermarked baseline generated with
  the same prompt and sampling settings, and run the Frequentist detector
  on both. Gemma 3 270M IT is also supported in the code
  (`WRAPPED_MODEL_CLASSES` in `app.py`) but left out of the dropdown since
  it's gated on Hugging Face and would need an `HF_TOKEN` Space secret.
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
- **Robustness Attacks** — reproduces the two perturbations evaluated in
  Supplementary Appendix C.6 ("Detectability under perturbation") of the
  paper: random word deletion (20%/50%, adjustable) and LLM paraphrasing,
  on a single generated example, showing how the p-value degrades as the
  attack gets stronger. The paraphrase attack uses the openly licensed
  [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
  (no gating, no `HF_TOKEN` needed) in place of the paper's Gemini Ultra, so
  it's a weaker paraphraser than the paper's. See the companion website at
  [mahn00rmalik.github.io/synthid-text](https://mahn00rmalik.github.io/synthid-text/)
  for a full write-up and results across multiple prompts.

## What's vendored here

This Space vendors a subset of the
[`synthid-text`](https://github.com/google-deepmind/synthid-text) package —
`hashing_function.py`, `logits_processing.py`, `synthid_mixin.py`,
`speculative_engine.py`, `detector_frequentist.py` — under `synthid_text/`,
so the Space has no JAX/Flax/optax/scikit-learn dependency. The trainable
**Bayesian detector** is not included; see the full repository for it.

## Credit

- **Paper**: Dathathri, S. et al. "Scalable watermarking for identifying
  large language model outputs." *Nature* 634, 818–823 (2024).
  https://doi.org/10.1038/s41586-024-08025-4
- **Original code**: [google-deepmind/synthid-text](https://github.com/google-deepmind/synthid-text)
- **This fork**: [Mahn00rMalik/synthid-text](https://github.com/Mahn00rMalik/synthid-text)
- This Space's app code was generated with AI assistance (Claude).


