# Castelao v1: final checks and steering (2026-12-29)

Zero-shot, lm-eval 0.4.13, at most 1,000 items per task. Drift: 200 truthfulqa_gl questions, greedy, 160 tokens, GlotLID.

## The candidate: gemma-4-E4B-it + chat adapter on all MLPs (`chatmlp`)

| gemma-4-E4B-it | galician_bench mean of 9 | without Belebele | Galician answers |
|---|---|---|---|
| as released | 0.403 | 0.410 | 15.5% |
| + system prompt | – | – | 89.5% |
| + chatmlp | **0.424** | **0.437** | 90.5% |
| + chatmlp + system prompt | – | – | **91.5%** |

The chat adapter does not cost benchmark accuracy: it is slightly up on 6 of 9 tasks (xnli +0.06,
paraphrase +0.04, paws +0.03, truthfulqa), down on Belebele (0.347 → 0.318, much less than the
plain-text adapter's 0.24). Single runs; differences of ~0.02 are within noise.

## Global PIQA, Galician (physical commonsense)

| model | non-parallel (2 choices, native-written, n=100) | parallel (4 choices, n=103) |
|---|---|---|
| Gemma 4 E4B (base) | 0.79 | 0.32 |
| gemma-4-E4B-it | 0.50 | 0.17 |
| gemma-4-E4B-it + chatmlp | 0.50 | 0.20 |
| Llama-3.1-Carballo 8B | **0.85** | 0.27 |

Carballo beats base Gemma on the native-written half. Instruct models score at or below chance with
plain log-likelihood scoring (no chat template), so this test says little about them; it should be
rerun as a chat-format question. The parallel half is near chance (0.25) for everyone.

## Activation steering (no training)

A Galician-minus-Portuguese/Spanish direction added at one layer. Best of 30 settings on 40 separate
questions, then the 200:

| setting | Galician answers | fluency (NLL, base 0.26) |
|---|---|---|
| none | 15.5% | 0.26 |
| layer 4 × 8 | 26.5% | 0.31 |
| layer 8 × 8 | 23.5% | 0.33 |

Steering works, weakly and only early in the network (layers 4–8); later layers do almost nothing.
It is far behind a system prompt (89.5%) or the chat adapter (90.5%), so it is not a candidate for v1.
It is a finding: the "which language do I answer in" decision is readable early but one direction does
not control it.
