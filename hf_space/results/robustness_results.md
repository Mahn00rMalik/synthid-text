# Robustness attack results

Config: `{'model_name': 'gpt2', 'seed': 0, 'ngram_len': 5, 'key': 654, 'depth': 30, 'context_history_size': 1024, 'num_leaves': 2, 'skip_first_ngram_calls': True, 'top_k': 40, 'temperature': 0.7, 'top_p': 0.99, 'max_new_tokens': 64, 'detect_threshold': 0.01}`

| # | Prompt | Original p | Del 20% p | Del 50% p | Paraphrase p |
|---|---|---|---|---|---|
| 0 | The future of renewable energy depends o | 1.11e-08 (detected) | 0.00422 (detected) | 0.567 (not detected) | 0.731 (not detected) |
| 1 | In a small village nestled between two m | 1.44e-10 (detected) | 9.18e-06 (detected) | 0.879 (not detected) | 0.689 (not detected) |
| 2 | The history of artificial intelligence b | 1.6e-12 (detected) | 1.94e-05 (detected) | 0.892 (not detected) | 0.12 (not detected) |
| 3 | Climate change is one of the most pressi | 2.4e-10 (detected) | 0.00244 (detected) | 0.849 (not detected) | 0.993 (not detected) |
| 4 | The benefits of regular exercise include | 7.59e-10 (detected) | 1.06e-08 (detected) | 0.3 (not detected) | 0.459 (not detected) |
