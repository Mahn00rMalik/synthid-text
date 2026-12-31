"""SynthID Text playground: a Gradio app for exploring tournament watermarking.

Vendors a subset of https://github.com/Mahn00rMalik/synthid-text (the
hashing, logits-processing, mixin, speculative-decoding and frequentist
detector modules; the trainable Bayesian detector is intentionally left out
to keep this Space lightweight and dependency-free of JAX/Flax). See that
repository and the Nature paper (Dathathri et al., 2024,
https://doi.org/10.1038/s41586-024-08025-4) for the full implementation and
background.
"""

import os
import random
import threading

import spaces
import gradio as gr
import torch
import transformers

from synthid_text import detector_frequentist
from synthid_text import logits_processing
from synthid_text import speculative_engine
from synthid_text import synthid_mixin

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
HF_TOKEN = os.environ.get("HF_TOKEN")

WRAPPED_MODEL_CLASSES = {
    "gpt2": synthid_mixin.SynthIDGPT2LMHeadModel,
    "distilgpt2": synthid_mixin.SynthIDGPT2LMHeadModel,
    "gpt2-medium": synthid_mixin.SynthIDGPT2LMHeadModel,
    # Gated on Hugging Face (needs an HF_TOKEN Space secret with access to
    # it), so it's left out of MODEL_CHOICES below to keep this Space
    # usable with zero setup. The wrapping support for it is still here if
    # you want to add it back: just include it in MODEL_CHOICES.
    "google/gemma-3-270m-it": synthid_mixin.SynthIDGemma3ForCausalLM,
}
MODEL_CHOICES = [
    m for m in WRAPPED_MODEL_CLASSES if m != "google/gemma-3-270m-it"
]

_cache = {}
_cache_lock = threading.Lock()


def _load(model_name: str, wrapped: bool):
  """Loads (and caches) a tokenizer and a wrapped or plain causal LM."""
  cache_key = (model_name, wrapped)
  with _cache_lock:
    if cache_key in _cache:
      return _cache[cache_key]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name, token=HF_TOKEN
    )
    if tokenizer.pad_token_id is None:
      tokenizer.pad_token = tokenizer.eos_token
    model_cls = (
        WRAPPED_MODEL_CLASSES[model_name]
        if wrapped
        else transformers.AutoModelForCausalLM
    )
    model = model_cls.from_pretrained(model_name, token=HF_TOKEN)
    model.to(DEVICE)
    model.eval()
    _cache[cache_key] = (tokenizer, model)
    return tokenizer, model


def _eos_token_id(model, tokenizer):
  eos = model.generation_config.eos_token_id
  if eos is None:
    eos = tokenizer.eos_token_id
  return eos


def _decode_tokens(tokenizer, token_ids):
  return [tokenizer.decode([t]) for t in token_ids.tolist()]


def _rescale(mean_g: float) -> float:
  """Maps a mean g-value in [0, 1] to a signed score in [-1, 1].

  0.5 (no signal, as expected under the null hypothesis) maps to 0; higher
  mean g-values (watermark signal) map toward +1.
  """
  return 2.0 * (mean_g - 0.5)


def _highlight_g_values(tokenizer, token_ids, g_values, mask, ngram_len):
  """Builds a HighlightedText value coloring tokens by their mean g-value.

  Args:
    tokenizer: Tokenizer used to decode individual tokens.
    token_ids: 1-D tensor of generated token IDs (prompt excluded).
    g_values: (num_scored, depth) float tensor from compute_g_values_and_mask.
    mask: (num_scored,) bool tensor from compute_g_values_and_mask.
    ngram_len: The ngram length used by the logits processor.

  Returns:
    A list of (token_str, score_or_None) tuples for gr.HighlightedText, where
    score is None for tokens that detection never scores (too early in the
    sequence, or a repeated/EOS-adjacent context).
  """
  strings = _decode_tokens(tokenizer, token_ids)
  offset = ngram_len - 1
  out = []
  for i, token_str in enumerate(strings):
    scored_idx = i - offset
    if scored_idx < 0 or scored_idx >= mask.shape[0] or not bool(
        mask[scored_idx]
    ):
      out.append((token_str, None))
    else:
      mean_g = float(g_values[scored_idx].mean())
      out.append((token_str, _rescale(mean_g)))
  return out


def _pipeline_stats(tokenizer, token_ids, g_values, mask, ngram_len, depth):
  """Collects the numbers needed to explain how a p-value was derived."""
  num_total = int(token_ids.shape[0])
  num_early = min(ngram_len - 1, num_total)
  num_eligible = int(mask.shape[0])
  num_scored = int(mask.sum().item())
  num_masked_extra = num_eligible - num_scored
  count = int((g_values * mask.unsqueeze(-1)).sum().item())
  n_trials = num_scored * depth

  example_token_str = None
  example_g = []
  scored_positions = mask.nonzero(as_tuple=True)[0]
  if len(scored_positions) > 0:
    idx = int(scored_positions[0])
    example_token_str = tokenizer.decode([token_ids[idx + num_early].item()])
    example_g = [int(v) for v in g_values[idx].tolist()]

  return {
      "num_total": num_total,
      "num_early": num_early,
      "num_eligible": num_eligible,
      "num_scored": num_scored,
      "num_masked_extra": num_masked_extra,
      "count": count,
      "n_trials": n_trials,
      "example_token_str": example_token_str,
      "example_g": example_g,
  }


PIPELINE_CSS = """
.wm-pipeline { display:flex; flex-wrap:wrap; gap:10px; margin-top:8px; align-items:stretch; }
.wm-stage {
  flex: 1 1 170px; min-width:170px;
  border:1px solid var(--border-color-primary);
  background: var(--background-fill-secondary);
  border-radius:8px; padding:10px 12px; font-size:0.85em;
}
.wm-stage h4 { margin:0 0 6px 0; font-size:0.95em; }
.wm-stage p { margin:4px 0; }
.g-chip-row { display:flex; flex-wrap:wrap; gap:3px; margin:4px 0; }
.g-chip {
  width:20px; height:20px; border-radius:4px; display:inline-flex;
  align-items:center; justify-content:center; font-size:0.75em; font-weight:600;
}
.g-one { background:#1a7f37; color:#fff; }
.g-zero { background: var(--border-color-primary); color: var(--body-text-color-subdued); }
.pipeline-example code, .wm-stage code {
  background:var(--background-fill-primary); padding:1px 4px; border-radius:4px;
}
.wm-verdict {
  border-radius:8px; padding:10px 12px; font-weight:700; margin-top:10px;
  border:2px solid; display:inline-block;
}
"""


def _build_pipeline_html(
    stats,
    p_value,
    compare_p_value,
    threshold,
    compare_label="unwatermarked baseline",
):
  """Renders a step-by-step explanation of how `p_value` was computed."""
  detected = p_value < threshold
  verdict_color = "#1a7f37" if detected else "#cf222e"
  verdict_text = "Watermark detected" if detected else "Watermark NOT detected"
  cmp_symbol = "&lt;" if detected else "&ge;"
  expected = stats["n_trials"] / 2
  compare_block = (
      f" ({compare_label} scored {compare_p_value:.3g})"
      if compare_p_value is not None
      else ""
  )

  if stats["example_token_str"] is not None:
    depth = len(stats["example_g"])
    chips = "".join(
        f'<span class="g-chip {"g-one" if g else "g-zero"}">{g}</span>'
        for g in stats["example_g"]
    )
    example_block = (
        f"Example scored token: <code>{stats['example_token_str']!r}</code>"
        f" &rarr; its {depth} tournament-layer g-values:"
        f'<div class="g-chip-row">{chips}</div>'
        f"({sum(stats['example_g'])} of {depth} layers rolled a 1 for this"
        " token)"
    )
  else:
    example_block = (
        "No token in this generation had enough unmasked context to score."
    )

  return f"""
<div class="wm-pipeline">
  <div class="wm-stage">
    <h4>1) Context window</h4>
    <p>Each token's context is the <code>ngram_len - 1</code> tokens before
    it. The first {stats['num_early']} generated tokens never have full
    context, so they're skipped by design.</p>
  </div>
  <div class="wm-stage">
    <h4>2) Masking</h4>
    <p>Of the remaining {stats['num_eligible']} tokens,
    {stats['num_masked_extra']} were masked out (their n-gram context was
    already seen, or sits next to an end-of-sequence token) &mdash; leaving
    <b>{stats['num_scored']}</b> scored tokens.</p>
  </div>
  <div class="wm-stage">
    <h4>3) Tournament g-values</h4>
    <p>For each scored token, <code>hash(context, token, key)</code> seeds a
    PRNG that outputs one 0/1 "g-value" per tournament layer (<code>depth</code>
    layers total). During generation, these same g-values tilted the sampling
    distribution toward tokens that scored 1, layer by layer.</p>
    <p class="pipeline-example">{example_block}</p>
  </div>
  <div class="wm-stage">
    <h4>4) Aggregate count</h4>
    <p>Sum every g-value over all scored tokens &times; tournament layers:
    <b>{stats['count']}</b> ones out of <b>{stats['n_trials']}</b> total
    coin flips (expected by chance: {expected:.1f}).</p>
  </div>
  <div class="wm-stage">
    <h4>5) Binomial test</h4>
    <p>If this text were <i>not</i> watermarked, those
    {stats['n_trials']} flips would be independent fair coins.
    p = P(X &ge; {stats['count']}) for X &sim; Binomial({stats['n_trials']},
    0.5) = <b>{p_value:.3g}</b>{compare_block}.</p>
  </div>
</div>
<div class="wm-verdict" style="border-color:{verdict_color};color:{verdict_color};">
  {verdict_text} &mdash; p = {p_value:.3g} {cmp_symbol} threshold &alpha; = {threshold:g}
</div>
"""


def _rerender_pipeline(threshold, cache):
  """Recomputes just the verdict/pipeline when the threshold slider moves."""
  if not cache:
    return gr.update()
  return _build_pipeline_html(
      cache["stats"],
      cache["p_value"],
      cache.get("base_p_value"),
      float(threshold),
      cache.get("compare_label", "unwatermarked baseline"),
  )


def _pipeline_stats_dual(
    tokenizer, token_ids, g_draft, mask_draft, g_target, mask_target, ngram_len
):
  """Collects the numbers needed to explain a dual-key p-value.

  Masking never depends on the key, so mask_draft and mask_target mark the
  same positions; only the g-values themselves differ between the two keys.
  """
  num_total = int(token_ids.shape[0])
  num_early = min(ngram_len - 1, num_total)
  num_eligible = int(mask_draft.shape[0])
  num_scored = int(mask_draft.sum().item())
  num_masked_extra = num_eligible - num_scored
  depth = int(g_draft.shape[-1])
  count_draft = int((g_draft * mask_draft.unsqueeze(-1)).sum().item())
  count_target = int((g_target * mask_target.unsqueeze(-1)).sum().item())
  count = count_draft + count_target
  n_trials = 2 * num_scored * depth

  example_token_str = None
  example_g_draft = []
  example_g_target = []
  scored_positions = mask_draft.nonzero(as_tuple=True)[0]
  if len(scored_positions) > 0:
    idx = int(scored_positions[0])
    example_token_str = tokenizer.decode([token_ids[idx + num_early].item()])
    example_g_draft = [int(v) for v in g_draft[idx].tolist()]
    example_g_target = [int(v) for v in g_target[idx].tolist()]

  return {
      "num_early": num_early,
      "num_eligible": num_eligible,
      "num_scored": num_scored,
      "num_masked_extra": num_masked_extra,
      "depth": depth,
      "count_draft": count_draft,
      "count_target": count_target,
      "count": count,
      "n_trials": n_trials,
      "example_token_str": example_token_str,
      "example_g_draft": example_g_draft,
      "example_g_target": example_g_target,
  }


def _build_pipeline_html_dual(stats, p_value, threshold):
  """Renders a step-by-step explanation of a dual-key p-value."""
  detected = p_value < threshold
  verdict_color = "#1a7f37" if detected else "#cf222e"
  verdict_text = "Watermark detected" if detected else "Watermark NOT detected"
  cmp_symbol = "&lt;" if detected else "&ge;"
  expected = stats["n_trials"] / 2

  def chip_row(values):
    return "".join(
        f'<span class="g-chip {"g-one" if v else "g-zero"}">{v}</span>'
        for v in values
    )

  if stats["example_token_str"] is not None:
    example_block = (
        f"Example scored token: <code>{stats['example_token_str']!r}</code>"
        f" &rarr; its {stats['depth']} g-values under each key:"
        "<div>key_draft:"
        f'<div class="g-chip-row">{chip_row(stats["example_g_draft"])}</div>'
        "key_target:"
        f'<div class="g-chip-row">{chip_row(stats["example_g_target"])}</div>'
        "</div>"
    )
  else:
    example_block = (
        "No token in this generation had enough unmasked context to score."
    )

  return f"""
<div class="wm-pipeline">
  <div class="wm-stage">
    <h4>1) Context window</h4>
    <p>Each token's context is the <code>ngram_len - 1</code> tokens before
    it. The first {stats['num_early']} generated tokens never have full
    context, so they're skipped by design.</p>
  </div>
  <div class="wm-stage">
    <h4>2) Masking</h4>
    <p>Of the remaining {stats['num_eligible']} tokens,
    {stats['num_masked_extra']} were masked out (repeated n-gram context, or
    adjacent to end-of-sequence) &mdash; leaving <b>{stats['num_scored']}</b>
    scored tokens. Masking never depends on the key, so it's identical for
    both <code>key_draft</code> and <code>key_target</code>.</p>
  </div>
  <div class="wm-stage">
    <h4>3) g-values under both keys</h4>
    <p>The detector doesn't know which key produced each token, so for every
    scored token it computes {stats['depth']} g-values under
    <code>key_draft</code> <i>and</i> {stats['depth']} under
    <code>key_target</code>, then pools both counts.</p>
    <p class="pipeline-example">{example_block}</p>
  </div>
  <div class="wm-stage">
    <h4>4) Aggregate count</h4>
    <p><code>key_draft</code> ones: <b>{stats['count_draft']}</b>.
    <code>key_target</code> ones: <b>{stats['count_target']}</b>.
    Pooled: <b>{stats['count']}</b> ones out of <b>{stats['n_trials']}</b>
    total coin flips (= 2 &times; {stats['num_scored']} tokens &times;
    {stats['depth']} layers; expected by chance: {expected:.1f}).</p>
  </div>
  <div class="wm-stage">
    <h4>5) Binomial test</h4>
    <p>If this text were watermarked with neither key, those
    {stats['n_trials']} flips would be independent fair coins.
    p = P(X &ge; {stats['count']}) for X &sim; Binomial({stats['n_trials']},
    0.5) = <b>{p_value:.3g}</b>.</p>
  </div>
</div>
<div class="wm-verdict" style="border-color:{verdict_color};color:{verdict_color};">
  {verdict_text} &mdash; p = {p_value:.3g} {cmp_symbol} threshold &alpha; = {threshold:g}
</div>
"""


def _rerender_pipeline_dual(threshold, cache):
  """Recomputes just the verdict/pipeline when the threshold slider moves."""
  if not cache:
    return gr.update()
  return _build_pipeline_html_dual(
      cache["stats"], cache["p_value"], float(threshold)
  )


@spaces.GPU(duration=120)
def generate_and_detect(
    prompt,
    model_name,
    seed,
    ngram_len,
    key,
    depth,
    context_history_size,
    num_leaves,
    skip_first_ngram_calls,
    top_k,
    temperature,
    top_p,
    max_new_tokens,
    detect_threshold,
):
  """Generates watermarked and baseline text and runs detection on both."""
  if not prompt.strip():
    raise gr.Error("Please enter a prompt.")
  try:
    tokenizer, wm_model = _load(model_name, wrapped=True)
    _, base_model = _load(model_name, wrapped=False)
  except Exception as e:  # pylint: disable=broad-except
    raise gr.Error(
        f"Could not load '{model_name}': {e}. Gated models (e.g. Gemma)"
        " need an HF_TOKEN Space secret with access to the model."
    ) from e

  inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
  prompt_len = inputs["input_ids"].shape[1]

  gen_kwargs = dict(
      do_sample=True,
      top_k=int(top_k),
      top_p=float(top_p),
      temperature=float(temperature),
      max_new_tokens=int(max_new_tokens),
      pad_token_id=tokenizer.pad_token_id,
  )

  torch.manual_seed(int(seed))
  wm_output = wm_model.generate(**inputs, **gen_kwargs)
  torch.manual_seed(int(seed))
  base_output = base_model.generate(**inputs, **gen_kwargs)

  wm_tokens = wm_output[:, prompt_len:]
  base_tokens = base_output[:, prompt_len:]
  wm_text = tokenizer.decode(wm_tokens[0], skip_special_tokens=True)
  base_text = tokenizer.decode(base_tokens[0], skip_special_tokens=True)

  eos_token_id = _eos_token_id(wm_model, tokenizer)

  def detect(tokens):
    processor = logits_processing.SynthIDLogitsProcessor(
        ngram_len=int(ngram_len),
        key=int(key),
        depth=int(depth),
        context_history_size=int(context_history_size),
        device=DEVICE,
        skip_first_ngram_calls=bool(skip_first_ngram_calls),
        num_leaves=int(num_leaves),
    )
    detector = detector_frequentist.FrequentistDetector(
        processor, eos_token_id=eos_token_id
    )
    p_value = float(detector.p_value(tokens)[0])
    g_values, mask = processor.compute_g_values_and_mask(
        input_ids=tokens, eos_token_id=eos_token_id
    )
    return p_value, g_values[0], mask[0]

  wm_p_value, wm_g, wm_mask = detect(wm_tokens)
  base_p_value, _, _ = detect(base_tokens)

  highlighted = _highlight_g_values(
      tokenizer, wm_tokens[0], wm_g, wm_mask, int(ngram_len)
  )

  stats = _pipeline_stats(
      tokenizer, wm_tokens[0], wm_g, wm_mask, int(ngram_len), int(depth)
  )
  pipeline_html = _build_pipeline_html(
      stats, wm_p_value, base_p_value, float(detect_threshold)
  )
  pipeline_cache = {
      "stats": stats,
      "p_value": wm_p_value,
      "base_p_value": base_p_value,
  }

  return (
      wm_text,
      base_text,
      wm_p_value,
      base_p_value,
      highlighted,
      pipeline_html,
      pipeline_cache,
  )


@spaces.GPU(duration=120)
def generate_speculative(
    prompt,
    target_name,
    draft_name,
    seed,
    ngram_len,
    key_draft,
    key_target,
    depth,
    context_history_size,
    top_k,
    temperature,
    draft_len,
    max_new_tokens,
    detect_threshold,
):
  """Runs dual-key speculative decoding and detection on the output."""
  if not prompt.strip():
    raise gr.Error("Please enter a prompt.")
  if int(key_draft) == int(key_target):
    raise gr.Error("key_draft and key_target must be different.")
  try:
    tokenizer, target_model = _load(target_name, wrapped=False)
    draft_tokenizer, draft_model = _load(draft_name, wrapped=False)
  except Exception as e:  # pylint: disable=broad-except
    raise gr.Error(f"Could not load target/draft model: {e}") from e

  if draft_tokenizer.vocab_size != tokenizer.vocab_size:
    raise gr.Error(
        "Target and draft models must share a tokenizer/vocabulary."
    )

  config = speculative_engine.DualKeyWatermarkingConfig(
      ngram_len=int(ngram_len),
      key_draft=int(key_draft),
      key_target=int(key_target),
      depth=int(depth),
      context_history_size=int(context_history_size),
      temperature=float(temperature),
      top_k=int(top_k),
      draft_len=int(draft_len),
      watermark_device=torch.device("cpu"),
      target_device=DEVICE,
      draft_device=DEVICE,
  )
  engine = speculative_engine.DualKeySpeculativeEngine(
      target_model=target_model, draft_model=draft_model, config=config
  )

  prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
  generator = torch.Generator(device="cpu").manual_seed(int(seed))
  eos_token_id = _eos_token_id(target_model, tokenizer)

  output = engine.generate(
      prompt_ids,
      max_new_tokens=int(max_new_tokens),
      eos_token_id=eos_token_id,
      generator=generator,
  )
  generated_ids = output.sequences[:, prompt_ids.shape[1] :]
  text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

  detector = detector_frequentist.DualKeyFrequentistDetector.from_config(
      config, eos_token_id=eos_token_id
  )
  p_value = float(detector.p_value(generated_ids)[0])

  g_draft, mask_draft = detector.draft_processor.compute_g_values_and_mask(
      input_ids=generated_ids, eos_token_id=eos_token_id
  )
  g_target, mask_target = detector.target_processor.compute_g_values_and_mask(
      input_ids=generated_ids, eos_token_id=eos_token_id
  )
  pipeline_stats = _pipeline_stats_dual(
      tokenizer,
      generated_ids[0],
      g_draft[0],
      mask_draft[0],
      g_target[0],
      mask_target[0],
      int(ngram_len),
  )
  pipeline_html = _build_pipeline_html_dual(
      pipeline_stats, p_value, float(detect_threshold)
  )
  pipeline_cache = {"stats": pipeline_stats, "p_value": p_value}

  origin_scores = {"draft": 0.6, "target_residual": -1.0, "target_bonus": 1.0}
  highlighted = [
      (tokenizer.decode([token_id]), origin_scores.get(origin, 0.0))
      for origin, token_id in output.token_origins
  ]

  stats = (
      f"Tokens generated: {output.tokens_generated}\n"
      f"Draft tokens proposed: {output.num_draft_tokens}\n"
      f"Accepted draft tokens: {output.num_accepted_tokens}\n"
      f"Acceptance rate: {output.acceptance_rate:.1%}\n"
      f"Speculative steps: {output.num_steps}"
  )
  return text, highlighted, stats, p_value, pipeline_html, pipeline_cache


# --- Robustness attacks (Supplementary Appendix C.6, "Detectability under
# perturbation") ---------------------------------------------------------
#
# The supplement evaluates exactly two perturbations against watermarked
# text generated from Gemma 2B-IT/7B-IT over 3,000 ELI5 prompts:
#   (a) random word deletion, deleting either 20% or 50% of words (defined
#       by space separation); and
#   (b) LLM paraphrasing with Gemini Ultra, prompted with:
#       "Paraphrase the following article, while retaining the same
#       semantic meaning, without losing any details. Please paraphrase
#       sentence by sentence. Don't summarize only.\nOriginal: {query}\n"
#       with output enforced to start with "Paraphrase:".
# Both are reported via TPR@FPR=1% as a function of text length (Fig. C3).
# This Space reproduces the same two perturbations on a single example
# (rather than a 3,000-prompt aggregate), and substitutes Qwen2.5-1.5B-
# Instruct (Apache-2.0, openly downloadable, no gating/HF_TOKEN needed) for
# Gemini Ultra in the paraphrase attack, since no Gemini Ultra access is
# available here; expect a weaker paraphrase than the paper's.

PAPER_PARAPHRASE_PROMPT = (
    "Paraphrase the following article, while retaining the same semantic"
    " meaning, without losing any details. Please paraphrase sentence by"
    " sentence. Don't summarize only.\nOriginal: {query}\n"
)
PARAPHRASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ATTACK_CHOICES = ["Random word deletion", "LLM paraphrase"]


def _attack_delete_words(text, delete_frac, seed):
  """Randomly deletes `delete_frac` of space-separated words.

  Matches Supplementary Appendix C.6: "we randomly delete either 20% or 50%
  of words (defined by space separation)."
  """
  words = text.split(" ")
  rng = random.Random(seed)
  kept = [w for w in words if rng.random() >= delete_frac]
  return " ".join(kept)


def _attack_paraphrase(text, seed):
  """Paraphrases `text` with a local instruction model.

  Uses the exact prompt template from Supplementary Appendix C.6 (which the
  paper applies with Gemini Ultra); this Space substitutes the openly
  licensed Qwen2.5-1.5B-Instruct, so results will be weaker than the
  paper's.
  """
  try:
    tokenizer, model = _load(PARAPHRASE_MODEL, wrapped=False)
  except Exception as e:  # pylint: disable=broad-except
    raise gr.Error(f"Could not load the paraphraser '{PARAPHRASE_MODEL}': {e}") from e
  chat = [{"role": "user", "content": PAPER_PARAPHRASE_PROMPT.format(query=text)}]
  prompt_text = tokenizer.apply_chat_template(
      chat, tokenize=False, add_generation_prompt=True
  )
  input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(DEVICE)
  torch.manual_seed(int(seed))
  output = model.generate(
      input_ids,
      do_sample=True,
      temperature=0.7,
      top_p=0.95,
      top_k=40,
      max_new_tokens=300,
      pad_token_id=tokenizer.pad_token_id,
  )
  decoded = tokenizer.decode(
      output[0, input_ids.shape[1] :], skip_special_tokens=True
  ).strip()
  if decoded.lower().startswith("paraphrase:"):
    decoded = decoded[len("paraphrase:") :].strip()
  return decoded or text


@spaces.GPU(duration=120)
def generate_for_attack(
    prompt,
    model_name,
    seed,
    ngram_len,
    key,
    depth,
    context_history_size,
    num_leaves,
    skip_first_ngram_calls,
    top_k,
    temperature,
    top_p,
    max_new_tokens,
    detect_threshold,
):
  """Generates watermarked text to be attacked, and detects it unperturbed."""
  if not prompt.strip():
    raise gr.Error("Please enter a prompt.")
  try:
    tokenizer, wm_model = _load(model_name, wrapped=True)
  except Exception as e:  # pylint: disable=broad-except
    raise gr.Error(f"Could not load '{model_name}': {e}") from e

  inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
  prompt_len = inputs["input_ids"].shape[1]
  gen_kwargs = dict(
      do_sample=True,
      top_k=int(top_k),
      top_p=float(top_p),
      temperature=float(temperature),
      max_new_tokens=int(max_new_tokens),
      pad_token_id=tokenizer.pad_token_id,
  )
  torch.manual_seed(int(seed))
  wm_output = wm_model.generate(**inputs, **gen_kwargs)
  wm_tokens = wm_output[:, prompt_len:]
  wm_text = tokenizer.decode(wm_tokens[0], skip_special_tokens=True)

  eos_token_id = _eos_token_id(wm_model, tokenizer)
  processor = logits_processing.SynthIDLogitsProcessor(
      ngram_len=int(ngram_len),
      key=int(key),
      depth=int(depth),
      context_history_size=int(context_history_size),
      device=DEVICE,
      skip_first_ngram_calls=bool(skip_first_ngram_calls),
      num_leaves=int(num_leaves),
  )
  detector = detector_frequentist.FrequentistDetector(
      processor, eos_token_id=eos_token_id
  )
  p_value = float(detector.p_value(wm_tokens)[0])
  g_values, mask = processor.compute_g_values_and_mask(
      input_ids=wm_tokens, eos_token_id=eos_token_id
  )
  highlighted = _highlight_g_values(
      tokenizer, wm_tokens[0], g_values[0], mask[0], int(ngram_len)
  )
  stats = _pipeline_stats(
      tokenizer, wm_tokens[0], g_values[0], mask[0], int(ngram_len), int(depth)
  )
  pipeline_html = _build_pipeline_html(stats, p_value, None, float(detect_threshold))
  pipeline_cache = {"stats": stats, "p_value": p_value, "base_p_value": None}

  attack_state = {
      "text": wm_text,
      "model_name": model_name,
      "ngram_len": int(ngram_len),
      "key": int(key),
      "depth": int(depth),
      "context_history_size": int(context_history_size),
      "num_leaves": int(num_leaves),
      "skip_first_ngram_calls": bool(skip_first_ngram_calls),
      "eos_token_id": eos_token_id,
      "p_value": p_value,
  }
  return wm_text, p_value, highlighted, pipeline_html, pipeline_cache, attack_state


@spaces.GPU(duration=120)
def run_attack(attack_state, attack_type, delete_pct, attack_seed, detect_threshold):
  """Applies the chosen Supplementary C.6 attack and re-runs detection."""
  if not attack_state:
    raise gr.Error("Generate a watermarked text first (step 1).")

  tokenizer, _ = _load(attack_state["model_name"], wrapped=False)

  if attack_type == "Random word deletion":
    attacked_text = _attack_delete_words(
        attack_state["text"], float(delete_pct) / 100.0, int(attack_seed)
    )
  elif attack_type == "LLM paraphrase":
    attacked_text = _attack_paraphrase(attack_state["text"], int(attack_seed))
  else:
    raise gr.Error(f"Unknown attack: {attack_type}")

  if not attacked_text.strip():
    raise gr.Error(
        "The attack deleted the entire text; try a lower percentage."
    )

  tokens = tokenizer(attacked_text, return_tensors="pt").to(DEVICE)["input_ids"]
  processor = logits_processing.SynthIDLogitsProcessor(
      ngram_len=attack_state["ngram_len"],
      key=attack_state["key"],
      depth=attack_state["depth"],
      context_history_size=attack_state["context_history_size"],
      device=DEVICE,
      skip_first_ngram_calls=attack_state["skip_first_ngram_calls"],
      num_leaves=attack_state["num_leaves"],
  )
  detector = detector_frequentist.FrequentistDetector(
      processor, eos_token_id=attack_state["eos_token_id"]
  )
  p_value = float(detector.p_value(tokens)[0])
  g_values, mask = processor.compute_g_values_and_mask(
      input_ids=tokens, eos_token_id=attack_state["eos_token_id"]
  )
  highlighted = _highlight_g_values(
      tokenizer, tokens[0], g_values[0], mask[0], attack_state["ngram_len"]
  )
  stats = _pipeline_stats(
      tokenizer,
      tokens[0],
      g_values[0],
      mask[0],
      attack_state["ngram_len"],
      attack_state["depth"],
  )
  pipeline_html = _build_pipeline_html(
      stats,
      p_value,
      attack_state["p_value"],
      float(detect_threshold),
      compare_label="pre-attack watermarked text",
  )
  pipeline_cache = {
      "stats": stats,
      "p_value": p_value,
      "base_p_value": attack_state["p_value"],
      "compare_label": "pre-attack watermarked text",
  }
  return attacked_text, p_value, highlighted, pipeline_html, pipeline_cache


ABOUT_MD = """
## Parameters, from the Nature paper and `docs/tournament.md`

| Parameter | Meaning | Paper default |
|---|---|---|
| `ngram_len` | Context length + 1: a context (`ngram_len - 1` preceding tokens) together with the token that follows it. | 5 |
| `key` / `key_draft`, `key_target` | Secret key(s) seeding the PRNG. Detection must use the same key(s) as generation. | n/a |
| `depth` | Number of tournament layers. More layers mean a stronger, more detectable signal but push the watermarked distribution further from the original (lower diversity for a fixed key). | 30 (autoregressive demo), 15 (speculative demo) |
| `context_history_size` | How many previous contexts are remembered to avoid re-watermarking a repeated n-gram (which would be distortionary). | 1024 |
| `num_leaves` | Leaves per tournament node. 2 is the standard non-distortionary tournament; speculative decoding requires exactly 2. | 2 |
| `skip_first_ngram_calls` | If true, the first `ngram_len - 1` generated tokens are left unwatermarked (their context is partly the zero-initialized state). | true |
| `top_k` | Watermarking always samples from (and only watermarks) the `top_k` most probable tokens at each step. | 40 |
| `temperature`, `top_p` | Standard sampling controls, applied *before* the watermark reweights the distribution. | n/a |
| `draft_len` | Number of tokens the draft model proposes per speculative step. | 4 |

### Reading the results

- **p-value** (Frequentist detector): the probability of seeing at least this
  many g-values equal to 1 if the text were *not* watermarked with this key.
  Small values (e.g. &lt; 0.01) are evidence of the watermark; an unwatermarked
  baseline should land close to uniform on [0, 1].
- **Per-token highlight**: color intensity shows each token's mean g-value
  across tournament layers, rescaled so 0 = no signal (as expected without
  the watermark) and the positive end = strong signal. Tokens with no color
  are never scored by detection (too early in the sequence, or a repeated
  context).
- **Dual-key speculative decoding**: colors instead show each token's origin
  — accepted draft proposal, residual replacement, or bonus token — matching
  Figure 2 of `docs/tournament.md`.
- **Robustness Attacks**: reproduces the two perturbations evaluated in
  Supplementary Appendix C.6 ("Detectability under perturbation") — random
  word deletion and LLM paraphrasing — on a single generated example, so you
  can see the p-value degrade as the attack gets stronger.

### What's not in this playground

The trainable **Bayesian detector** (`detector_bayesian.py`) offers stronger
detection but needs per-key training data and a JAX/Flax dependency, so it's
left out of this lightweight Space. See the
[full repository](https://github.com/Mahn00rMalik/synthid-text) and the
[Nature paper](https://doi.org/10.1038/s41586-024-08025-4) for it, and for
the complete derivation of this scheme.

**Gemma 3 270M IT** is wrapped and supported in this Space's code
(`WRAPPED_MODEL_CLASSES` in `app.py`), but it's a gated model on Hugging
Face and left out of the Model dropdowns so the Space works with zero
setup. To use it, accept its license at
[google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it),
add an `HF_TOKEN` Space secret with access to it, and add
`"google/gemma-3-270m-it"` back to `MODEL_CHOICES` in `app.py`.
"""

EXAMPLE_PROMPTS = [
    "The future of renewable energy depends on",
    "In a small village nestled between two mountains,",
    "The history of artificial intelligence began with",
]

with gr.Blocks(title="SynthID Text Playground") as demo:
  gr.Markdown(
      "# SynthID Text Playground\n"
      "Explore tournament watermarking and detection from the SynthID Text"
      " Nature paper. Generation runs on"
      f" **{DEVICE.type.upper()}**; the first call to a model downloads and"
      " loads it, so expect a short delay."
  )
  gr.HTML(f"<style>{PIPELINE_CSS}</style>", visible=False)

  with gr.Tab("Generate & Detect"):
    with gr.Row():
      with gr.Column(scale=1):
        model_name = gr.Dropdown(
            MODEL_CHOICES, value="gpt2", label="Model"
        )
        prompt = gr.Textbox(
            label="Prompt", lines=3, value=EXAMPLE_PROMPTS[0]
        )
        gr.Examples(EXAMPLE_PROMPTS, inputs=prompt, label="Example prompts")
        seed = gr.Number(value=0, precision=0, label="Seed")
        with gr.Accordion("Watermarking config", open=True):
          ngram_len = gr.Slider(2, 10, value=5, step=1, label="ngram_len")
          key = gr.Number(value=654, precision=0, label="key")
          depth = gr.Slider(1, 60, value=30, step=1, label="depth")
          context_history_size = gr.Slider(
              16, 4096, value=1024, step=16, label="context_history_size"
          )
          num_leaves = gr.Slider(2, 8, value=2, step=1, label="num_leaves")
          skip_first_ngram_calls = gr.Checkbox(
              value=True, label="skip_first_ngram_calls"
          )
        with gr.Accordion("Sampling config", open=True):
          top_k = gr.Slider(2, 100, value=40, step=1, label="top_k")
          temperature = gr.Slider(
              0.1, 2.0, value=0.7, step=0.05, label="temperature"
          )
          top_p = gr.Slider(0.1, 1.0, value=0.99, step=0.01, label="top_p")
          max_new_tokens = gr.Slider(
              8, 256, value=64, step=8, label="max_new_tokens"
          )
        run_btn = gr.Button("Generate & Detect", variant="primary")
      with gr.Column(scale=1):
        wm_text = gr.Textbox(label="Watermarked generation", lines=6)
        base_text = gr.Textbox(
            label="Baseline (unwatermarked) generation", lines=6
        )
        with gr.Row():
          wm_p_value = gr.Number(label="Watermarked p-value")
          base_p_value = gr.Number(label="Baseline p-value")
        highlighted = gr.HighlightedText(
            label="Per-token watermark signal (watermarked text)",
            show_legend=False,
        )
        detect_threshold = gr.Slider(
            0.0005,
            0.2,
            value=0.01,
            step=0.0005,
            label="Detection threshold (α)",
            info=(
                "p-value below this ⇒ verdict flips to 'detected'. Drag it"
                " after generating to see the verdict below update live."
            ),
        )
        gr.Markdown("#### How this p-value was computed")
        pipeline_html = gr.HTML()
        pipeline_cache = gr.State()

    run_btn.click(
        generate_and_detect,
        inputs=[
            prompt,
            model_name,
            seed,
            ngram_len,
            key,
            depth,
            context_history_size,
            num_leaves,
            skip_first_ngram_calls,
            top_k,
            temperature,
            top_p,
            max_new_tokens,
            detect_threshold,
        ],
        outputs=[
            wm_text,
            base_text,
            wm_p_value,
            base_p_value,
            highlighted,
            pipeline_html,
            pipeline_cache,
        ],
    )
    detect_threshold.change(
        _rerender_pipeline,
        inputs=[detect_threshold, pipeline_cache],
        outputs=[pipeline_html],
    )

  with gr.Tab("Dual-Key Speculative Decoding"):
    with gr.Row():
      with gr.Column(scale=1):
        target_name = gr.Dropdown(
            ["gpt2", "gpt2-medium"], value="gpt2", label="Target model"
        )
        draft_name = gr.Dropdown(
            ["distilgpt2", "gpt2"], value="distilgpt2", label="Draft model"
        )
        spec_prompt = gr.Textbox(
            label="Prompt", lines=3, value=EXAMPLE_PROMPTS[1]
        )
        spec_seed = gr.Number(value=0, precision=0, label="Seed")
        with gr.Accordion("Watermarking config", open=True):
          spec_ngram_len = gr.Slider(2, 10, value=5, step=1, label="ngram_len")
          key_draft = gr.Number(value=42, precision=0, label="key_draft")
          key_target = gr.Number(value=84, precision=0, label="key_target")
          spec_depth = gr.Slider(1, 60, value=15, step=1, label="depth")
          spec_context_history_size = gr.Slider(
              16, 4096, value=1024, step=16, label="context_history_size"
          )
        with gr.Accordion("Sampling config", open=True):
          spec_top_k = gr.Slider(2, 100, value=40, step=1, label="top_k")
          spec_temperature = gr.Slider(
              0.1, 2.0, value=0.7, step=0.05, label="temperature"
          )
          draft_len = gr.Slider(1, 10, value=4, step=1, label="draft_len")
          spec_max_new_tokens = gr.Slider(
              8, 256, value=64, step=8, label="max_new_tokens"
          )
        spec_btn = gr.Button("Generate & Detect", variant="primary")
      with gr.Column(scale=1):
        spec_text = gr.Textbox(label="Generated text", lines=6)
        spec_highlighted = gr.HighlightedText(
            label=(
                "Token origin (green=bonus, teal=accepted draft,"
                " red=residual replacement)"
            ),
            show_legend=False,
        )
        spec_stats = gr.Textbox(label="Speculative decoding stats", lines=5)
        spec_p_value = gr.Number(label="p-value (pooled draft+target keys)")
        spec_detect_threshold = gr.Slider(
            0.0005,
            0.2,
            value=0.01,
            step=0.0005,
            label="Detection threshold (α)",
            info=(
                "p-value below this ⇒ verdict flips to 'detected'. Drag it"
                " after generating to see the verdict below update live."
            ),
        )
        gr.Markdown("#### How this p-value was computed")
        spec_pipeline_html = gr.HTML()
        spec_pipeline_cache = gr.State()

    spec_btn.click(
        generate_speculative,
        inputs=[
            spec_prompt,
            target_name,
            draft_name,
            spec_seed,
            spec_ngram_len,
            key_draft,
            key_target,
            spec_depth,
            spec_context_history_size,
            spec_top_k,
            spec_temperature,
            draft_len,
            spec_max_new_tokens,
            spec_detect_threshold,
        ],
        outputs=[
            spec_text,
            spec_highlighted,
            spec_stats,
            spec_p_value,
            spec_pipeline_html,
            spec_pipeline_cache,
        ],
    )
    spec_detect_threshold.change(
        _rerender_pipeline_dual,
        inputs=[spec_detect_threshold, spec_pipeline_cache],
        outputs=[spec_pipeline_html],
    )

  with gr.Tab("Robustness Attacks"):
    gr.Markdown(
        "Reproduces Supplementary Appendix C.6 (\"Detectability under"
        " perturbation\") of the Nature paper: generate watermarked text,"
        " then attack it and see how much the p-value degrades. The paper"
        " aggregates this over 3,000 ELI5 prompts with Gemma 2B/7B-IT and"
        " Gemini Ultra as the paraphraser (via TPR@FPR=1%); this is a"
        " single-example, interactive version, and the paraphrase attack"
        " uses the openly licensed **Qwen2.5-1.5B-Instruct** (no gating, no"
        " HF_TOKEN needed) in place of Gemini Ultra, so it's a weaker"
        " paraphraser than the paper's."
    )
    with gr.Row():
      with gr.Column(scale=1):
        atk_model_name = gr.Dropdown(
            MODEL_CHOICES, value="gpt2", label="Model"
        )
        atk_prompt = gr.Textbox(
            label="Prompt", lines=3, value=EXAMPLE_PROMPTS[2]
        )
        gr.Examples(EXAMPLE_PROMPTS, inputs=atk_prompt, label="Example prompts")
        atk_seed = gr.Number(value=0, precision=0, label="Seed")
        with gr.Accordion("Watermarking config", open=False):
          atk_ngram_len = gr.Slider(2, 10, value=5, step=1, label="ngram_len")
          atk_key = gr.Number(value=654, precision=0, label="key")
          atk_depth = gr.Slider(1, 60, value=30, step=1, label="depth")
          atk_context_history_size = gr.Slider(
              16, 4096, value=1024, step=16, label="context_history_size"
          )
          atk_num_leaves = gr.Slider(2, 8, value=2, step=1, label="num_leaves")
          atk_skip_first_ngram_calls = gr.Checkbox(
              value=True, label="skip_first_ngram_calls"
          )
        with gr.Accordion("Sampling config", open=False):
          atk_top_k = gr.Slider(2, 100, value=40, step=1, label="top_k")
          atk_temperature = gr.Slider(
              0.1, 2.0, value=0.7, step=0.05, label="temperature"
          )
          atk_top_p = gr.Slider(0.1, 1.0, value=0.99, step=0.01, label="top_p")
          atk_max_new_tokens = gr.Slider(
              8, 256, value=128, step=8, label="max_new_tokens"
          )
        atk_gen_btn = gr.Button("1) Generate watermarked text", variant="primary")
      with gr.Column(scale=1):
        orig_text = gr.Textbox(label="Watermarked text (before attack)", lines=6)
        orig_p_value = gr.Number(label="p-value (before attack)")
        orig_highlighted = gr.HighlightedText(
            label="Per-token watermark signal (before attack)",
            show_legend=False,
        )

    gr.Markdown("---\n#### 2) Choose an attack (Supplementary Appendix C.6)")
    with gr.Row():
      with gr.Column(scale=1):
        attack_type = gr.Radio(
            ATTACK_CHOICES, value="Random word deletion", label="Attack"
        )
        delete_pct = gr.Slider(
            0,
            90,
            value=20,
            step=5,
            label="Words deleted (%)",
            info=(
                "Paper tests exactly 20% and 50%; drag to explore other"
                " rates."
            ),
        )
        attack_seed = gr.Number(
            value=0, precision=0, label="Attack randomness seed"
        )
        attack_btn = gr.Button("2) Apply attack & re-detect", variant="primary")
      with gr.Column(scale=1):
        attacked_text = gr.Textbox(label="Attacked text", lines=6)
        attacked_p_value = gr.Number(label="p-value (after attack)")
        attacked_highlighted = gr.HighlightedText(
            label="Per-token watermark signal (after attack)",
            show_legend=False,
        )

    atk_detect_threshold = gr.Slider(
        0.0005,
        0.2,
        value=0.01,
        step=0.0005,
        label="Detection threshold (α)",
        info="p-value below this ⇒ verdict flips to 'detected'.",
    )
    gr.Markdown("#### How the before/after p-values were computed")
    with gr.Row():
      with gr.Column():
        gr.Markdown(
            "##### <span style='color:#656d76;'>⬅ BEFORE attack"
            " (original watermarked text)</span>"
        )
        orig_pipeline_html = gr.HTML()
      with gr.Column():
        gr.Markdown(
            "##### <span style='color:#cf222e;'>AFTER attack"
            " (perturbed text) ➡</span>"
        )
        atk_pipeline_html = gr.HTML()
    orig_pipeline_cache = gr.State()
    atk_pipeline_cache = gr.State()
    attack_state = gr.State()

    attack_type.change(
        lambda t: gr.update(visible=(t == "Random word deletion")),
        inputs=attack_type,
        outputs=delete_pct,
    )
    atk_gen_btn.click(
        generate_for_attack,
        inputs=[
            atk_prompt,
            atk_model_name,
            atk_seed,
            atk_ngram_len,
            atk_key,
            atk_depth,
            atk_context_history_size,
            atk_num_leaves,
            atk_skip_first_ngram_calls,
            atk_top_k,
            atk_temperature,
            atk_top_p,
            atk_max_new_tokens,
            atk_detect_threshold,
        ],
        outputs=[
            orig_text,
            orig_p_value,
            orig_highlighted,
            orig_pipeline_html,
            orig_pipeline_cache,
            attack_state,
        ],
    )
    attack_btn.click(
        run_attack,
        inputs=[attack_state, attack_type, delete_pct, attack_seed, atk_detect_threshold],
        outputs=[
            attacked_text,
            attacked_p_value,
            attacked_highlighted,
            atk_pipeline_html,
            atk_pipeline_cache,
        ],
    )
    atk_detect_threshold.change(
        _rerender_pipeline,
        inputs=[atk_detect_threshold, orig_pipeline_cache],
        outputs=[orig_pipeline_html],
    )
    atk_detect_threshold.change(
        _rerender_pipeline,
        inputs=[atk_detect_threshold, atk_pipeline_cache],
        outputs=[atk_pipeline_html],
    )

  with gr.Tab("About"):
    gr.Markdown(ABOUT_MD)

if __name__ == "__main__":
  demo.queue().launch()
