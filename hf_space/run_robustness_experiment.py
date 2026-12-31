"""Runs the Robustness Attacks tab's two attacks over several prompts.

Reproduces, on a handful of local examples, the two perturbations from
Supplementary Appendix C.6 ("Detectability under perturbation") of the
Nature paper: random word deletion (20% and 50%) and LLM paraphrasing.
Reuses app.py's own generate_for_attack/run_attack so the numbers here
match what the "Robustness Attacks" tab would show for the same prompt and
config. Results are saved to results/.
"""

import argparse
import csv
import json
import os

import app

PROMPTS = [
    "The future of renewable energy depends on",
    "In a small village nestled between two mountains,",
    "The history of artificial intelligence began with",
    "Climate change is one of the most pressing challenges of",
    "The benefits of regular exercise include",
]

CONFIG = dict(
    model_name="gpt2",
    seed=0,
    ngram_len=5,
    key=654,
    depth=30,
    context_history_size=1024,
    num_leaves=2,
    skip_first_ngram_calls=True,
    top_k=40,
    temperature=0.7,
    top_p=0.99,
    max_new_tokens=64,
    detect_threshold=0.01,
)
ATTACK_SEED = 0
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _run_one(prompt):
  wm_text, orig_p, _, _, _, attack_state = app.generate_for_attack(
      prompt=prompt, **CONFIG
  )
  del_20_text, del_20_p, *_ = app.run_attack(
      attack_state,
      "Random word deletion",
      20,
      ATTACK_SEED,
      CONFIG["detect_threshold"],
  )
  del_50_text, del_50_p, *_ = app.run_attack(
      attack_state,
      "Random word deletion",
      50,
      ATTACK_SEED,
      CONFIG["detect_threshold"],
  )
  para_text, para_p, *_ = app.run_attack(
      attack_state, "LLM paraphrase", 0, ATTACK_SEED, CONFIG["detect_threshold"]
  )

  threshold = CONFIG["detect_threshold"]

  def entry(text, p_value):
    return {"text": text, "p_value": p_value, "detected": p_value < threshold}

  return {
      "prompt": prompt,
      "original": entry(wm_text, orig_p),
      "delete_20pct": entry(del_20_text, del_20_p),
      "delete_50pct": entry(del_50_text, del_50_p),
      "paraphrase": entry(para_text, para_p),
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--max-new-tokens", type=int, default=CONFIG["max_new_tokens"])
  parser.add_argument(
      "--suffix",
      default="",
      help="Appended to output filenames, e.g. '_long256' to avoid"
      " overwriting a previous run's results.",
  )
  args = parser.parse_args()
  CONFIG["max_new_tokens"] = args.max_new_tokens

  os.makedirs(RESULTS_DIR, exist_ok=True)
  results = []
  for i, prompt in enumerate(PROMPTS):
    print(f"[{i + 1}/{len(PROMPTS)}] {prompt!r}")
    results.append(_run_one(prompt))
    print(
        f"  original p={results[-1]['original']['p_value']:.3g}"
        f"  del20 p={results[-1]['delete_20pct']['p_value']:.3g}"
        f"  del50 p={results[-1]['delete_50pct']['p_value']:.3g}"
        f"  paraphrase p={results[-1]['paraphrase']['p_value']:.3g}"
    )

  json_path = os.path.join(RESULTS_DIR, f"robustness_results{args.suffix}.json")
  with open(json_path, "w", encoding="utf-8") as f:
    json.dump({"config": CONFIG, "results": results}, f, indent=2, ensure_ascii=False)

  csv_path = os.path.join(RESULTS_DIR, f"robustness_results{args.suffix}.csv")
  with open(csv_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["prompt_id", "prompt", "attack", "p_value", f"detected_at_alpha={CONFIG['detect_threshold']}"]
    )
    for i, r in enumerate(results):
      for attack in ("original", "delete_20pct", "delete_50pct", "paraphrase"):
        writer.writerow(
            [i, r["prompt"], attack, r[attack]["p_value"], r[attack]["detected"]]
        )

  md_path = os.path.join(RESULTS_DIR, f"robustness_results{args.suffix}.md")
  with open(md_path, "w", encoding="utf-8") as f:
    f.write(
        "# Robustness attack results\n\n"
        f"Config: `{CONFIG}`\n\n"
        "| # | Prompt | Original p | Del 20% p | Del 50% p | Paraphrase p |\n"
        "|---|---|---|---|---|---|\n"
    )
    for i, r in enumerate(results):
      f.write(
          f"| {i} | {r['prompt'][:40]} "
          f"| {r['original']['p_value']:.3g} "
          f"({'detected' if r['original']['detected'] else 'not detected'}) "
          f"| {r['delete_20pct']['p_value']:.3g} "
          f"({'detected' if r['delete_20pct']['detected'] else 'not detected'}) "
          f"| {r['delete_50pct']['p_value']:.3g} "
          f"({'detected' if r['delete_50pct']['detected'] else 'not detected'}) "
          f"| {r['paraphrase']['p_value']:.3g} "
          f"({'detected' if r['paraphrase']['detected'] else 'not detected'}) |\n"
      )

  print(f"\nSaved {json_path}\nSaved {csv_path}\nSaved {md_path}")


if __name__ == "__main__":
  main()
