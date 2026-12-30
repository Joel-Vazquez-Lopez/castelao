# The v1 chat recipe on base Gemma (2026-12-29)

Same data and settings as Castelao v1 (all MLPs, rank 16, 1,300 steps, reply-only loss, v1 chat data), but
trained on **base** `google/gemma-4-E4B` (11b8250e) instead of the chat model, with the chat template and
stop tokens borrowed from `gemma-4-E4B-it` (`--tokenizer`). Drift: 200 truthfulqa_gl questions, greedy, 160
tokens. Benchmarks: zero-shot, at most 300 items per task (same items as `results/blend-2026-12-29/`).

| | base Gemma | **chatbase** (this run) | Castelao v1 |
|---|---|---|---|
| answers in Galician | — | **93.0%** | 90.5% |
| answers stuck repeating | — | 3.5% | **1.5%** |
| median answer length | — | 128 chars | 143 chars |
| galician_bench, mean of 9 (300 items) | **0.495** | 0.400 | 0.414 |
| Belebele | 0.743 | 0.250 | 0.383 |
| XStoryCloze | 0.690 | 0.500 | 0.480 |

**Reading.** Base Gemma learns to chat in Galician from 4,816 conversations as well as the chat model
does (93% Galician answers, few loops), but the chat training costs it the benchmark lead it started with:
0.495 → 0.400, below v1. Belebele and XStoryCloze fall to chance, the same pattern seen when Gemma's own chat
model is scored by log-likelihood. So starting from base does not close the gap to Carballo-Instr3 (0.475);
the loss comes from chat training itself, not from Google's instruction tuning. v1 stays the release candidate.
