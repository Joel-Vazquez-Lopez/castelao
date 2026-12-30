# Castelao v1 chat: gemma-4-E4B-it + layer-41 Galician adapter

## Which language does it answer Galician questions in?

200 questions from proxectonos/truthfulqa_gl, chat template, greedy, 160 new tokens; GlotLID on each
answer (checked by reading samples: the labels are right).

| | Galician | Portuguese | Spanish | English |
|---|---|---|---|---|
| gemma-4-E4B-it | 15.5% | 58.5% | 26.0% | 0% |
| + layer-41 adapter | 27.5% | 50.5% | 21.5% | 0.5% |

The original chat model answers Galician questions in Portuguese or Spanish 84.5% of the time. The
adapter nearly doubles the Galician answers (25 answers switch to Galician, 1 switches away), but most
answers stay Portuguese or Spanish: an adapter trained on plain sentences changes the wording, not the
model's choice of reply language, which instruction tuning fixed. Not yet tried: a system prompt asking
for Galician, and training on Galician chat (question → answer) data.

## galician_bench (zero-shot, at most 1,000 items)

| task | it | it + adapter | change |
|---|---|---|---|
| belebele_glg_Latn | 0.347 | 0.241 | -0.106 |
| galcola_fixed | 0.516 | 0.514 | -0.002 |
| openbookqa_gl | 0.204 | 0.174 | -0.030 |
| parafrases_gl_fixed | 0.527 | 0.551 | +0.024 |
| paws_gl | 0.584 | 0.623 | +0.039 |
| truthfulqa_gl_mc1 | 0.215 | 0.288 | +0.072 |
| truthfulqa_gl_mc2 | 0.329 | 0.430 | +0.102 |
| xnli_gl | 0.411 | 0.452 | +0.041 |
| xstorycloze_gl_fixed | 0.490 | 0.504 | +0.014 |
| mean | 0.403 | 0.420 | +0.017 |

On the chat model the adapter helps on average (+1.7 points; TruthfulQA, XNLI, PAWS up), and
Belebele falls from 0.35 to 0.24. The chat model is weaker than the base model on these log-likelihood
tasks either way (0.40 vs 0.50), as usual for instruction-tuned models scored zero-shot this way.
