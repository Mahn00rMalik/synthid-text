# Robustness attack results

Config: `{'model_name': 'gpt2', 'seed': 0, 'ngram_len': 5, 'key': 654, 'depth': 30, 'context_history_size': 1024, 'num_leaves': 2, 'skip_first_ngram_calls': True, 'top_k': 40, 'temperature': 0.7, 'top_p': 0.99, 'max_new_tokens': 256, 'detect_threshold': 0.01}`

| # | Prompt | Original p | Del 20% p | Del 50% p | Paraphrase p |
|---|---|---|---|---|---|
| 0 | The future of renewable energy depends o | 1.56e-09 (detected) | 0.00233 (detected) | 0.512 (not detected) | 0.648 (not detected) |
| 1 | In a small village nestled between two m | 2.08e-36 (detected) | 1.35e-10 (detected) | 0.765 (not detected) | 0.8 (not detected) |
| 2 | The history of artificial intelligence b | 1.97e-25 (detected) | 5.69e-09 (detected) | 0.142 (not detected) | 0.0117 (not detected) |
| 3 | Climate change is one of the most pressi | 6.66e-28 (detected) | 1.96e-08 (detected) | 0.0183 (not detected) | 0.877 (not detected) |
| 4 | The benefits of regular exercise include | 9.2e-17 (detected) | 5.93e-10 (detected) | 0.341 (not detected) | 0.738 (not detected) |
