# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reference implementation (not production) of SynthID Text, the tournament
watermarking/detection scheme from the Nature paper (Dathathri et al., 2024).
It patches Hugging Face Transformers models to watermark sampled text and
provides detectors to test for the watermark. See `docs/tournament.md` for the
full algorithmic spec (pseudocode for generation, speculative decoding, and
both detectors) — read it before changing any watermarking/detection logic;
the source should match that document exactly.

## Commands

```shell
# Install from source with test deps (editable)
pip install -e '.[test]'

# Run the full test suite
pytest .
# or, as CI does it:
pytest -v

# Run a single test file / test case
pytest src/synthid_text/hashing_function_test.py
pytest src/synthid_text/logits_processing_test.py -k test_name

# Notebook-only extras (accelerate, datasets, ipywidgets, pandas, notebook)
pip install '.[notebook-local]'
python -m notebook

# GPU build of JAX for training the Bayesian detector on CUDA
pip install '.[cuda]'
```

CI (`.github/workflows/ci.yaml`) runs `pip install -e '.[test]'` then
`pytest -v` on Python 3.9–3.11 (the `pyproject.toml` floor is 3.11; mind the
gap if touching syntax/typing). There is no separate lint step configured.

Every `*_test.py` file sits next to the module it tests in
`src/synthid_text/`; that's the whole layout convention — no separate `tests/`
tree.

## Architecture

Everything lives in `src/synthid_text/`. The dependency flow is:

```
hashing_function.py  →  logits_processing.py  →  synthid_mixin.py
                                               →  speculative_engine.py
                                               →  detector_frequentist.py
                                               →  detector_bayesian.py
                      →  g_value_expectations.py (used by detector_bayesian.py)
```

- **`hashing_function.py`** — Threefry 2x32 counter-based PRNG in PyTorch
  (20 rounds), operating on 64-bit keys as two 32-bit words. Produces
  pseudorandom Bernoulli(0.5) bits ("g-values") directly from the bitstream —
  no intermediate float sampling. Not a vetted cryptographic primitive; keys
  are limited to 63 bits. `recursively_fold_in` combines the secret key with
  ngram context to seed per-step randomness.

- **`logits_processing.py`** — The core watermarking math, independent of any
  specific model. `SynthIDLogitsProcessor` (a `transformers.LogitsProcessor`)
  is **stateful and single-use**: one instance per generation call, invoked
  exactly once per generated token with `input_ids` one token longer each
  time. It maintains `SynthIDState` (rolling ngram context +
  `context_history` ring buffer for repeated-context masking). `update_scores`
  implements the non-distortionary tournament (num_leaves=2 case); more
  general `update_scores_distortionary` supports num_leaves > 2. The first
  `ngram_len - 1` calls are unwatermarked by default
  (`skip_first_ngram_calls`) since their context is partly the zero-init
  state. `compute_g_values_and_mask` (used by both detectors) replays the
  same masking rule used at generation time (insufficient context, repeated
  context, EOS-adjacent ngrams) so that under the null hypothesis the scored
  g-values are i.i.d. Bernoulli(0.5).

- **`synthid_mixin.py`** — Wires `SynthIDLogitsProcessor` into
  `transformers.GenerationMixin` via `SynthIDSparseTopKMixin`, producing
  `SynthIDGPT2LMHeadModel`, `SynthIDGemmaForCausalLM`,
  `SynthIDGemma3ForCausalLM`. The watermark processor is appended *after*
  every other logits processor/warper (temperature, top-k, top-p, repetition
  penalty) that `generate()` builds, so it reweights exactly the distribution
  that would otherwise be sampled — this ordering is load-bearing, don't
  reorder it. Requires `do_sample=True`, `num_beams=1`, `top_k >= 2`; raises
  on assisted/prompt-lookup decoding, continuous batching, or a
  Transformers-native `watermarking_config`, because each would desync the
  per-sequence watermarking state from the emitted tokens or double-watermark.
  `DEFAULT_WATERMARKING_CONFIG` uses public demo key `654` — never treat it as
  secret.

- **`speculative_engine.py`** — Standalone dual-key speculative decoding
  (`DualKeySpeculativeEngine`, `DualKeyWatermarkingConfig`): a draft model's
  proposals are watermarked with `key_draft`, while residual/bonus tokens
  from the target model are watermarked with `key_target`. This dual-key
  design keeps the speculative acceptance rate unchanged in expectation
  (single-key speculative watermarking would reduce it — see
  `docs/tournament.md` §2.1 and §5 for why). Target and draft models may run
  on different devices; watermarking itself defaults to CPU
  (`watermark_device`). Batch size is fixed at 1.

- **`detector_frequentist.py`** — No-training detector. `FrequentistDetector`
  gives an exact binomial p-value per sequence from the count of g-values
  equal to 1 among unmasked positions. `DualKeyFrequentistDetector` pools
  g-values computed under *both* `key_draft` and `key_target` (the detector
  can't know which key produced which token) and requires the two processors
  to agree on everything except `key`.

- **`detector_bayesian.py`** — Trainable detector (`BayesianDetectorModule` /
  `BayesianDetector`, Flax/JAX) offering stronger detection power than the
  frequentist test at the cost of requiring training data
  (`train_best_detector`, `process_outputs_for_training`). Must be retrained
  per watermarking key. Runs on CPU by default; install the `cuda` extra to
  train on GPU. `g_value_expectations.py` supplies closed-form expected
  g-value means consumed during training/evaluation.

- **`torch_testing.py`** — Shared `torch_device()` helper for tests (prefers
  CUDA when available).

### Invariants to preserve when editing watermarking/detection code

- `SynthIDLogitsProcessor` instances are not reusable across generations and
  not safe to share across sequences in continuous batching — a fresh
  instance per `generate()` call is required.
- The watermark must always be the *last* transform before sampling; nothing
  but the final sample step may run after it.
- Detection's masking logic must exactly reproduce generation's masking logic
  (`is_masked` equivalent), or the independence assumption behind the
  binomial p-value breaks down.
- `key`, `key_draft`, `key_target` are ints in `[0, 2**63)`; dual-key configs
  require `key_draft != key_target`.
- When watermarking a distribution, never mutate the input distribution in
  place — speculative sampling needs the unwatermarked version after the
  watermarked one has been derived from it.

## Reference data

`data/human_eval.jsonl` holds human evaluation comparisons of watermarked vs.
unwatermarked text generated from Gemma 7B; prompts must be joined in from the
`eli5/LFQA_reddit` TFDS dataset (see README "Human Data" section for the join
code) since they aren't stored locally.
