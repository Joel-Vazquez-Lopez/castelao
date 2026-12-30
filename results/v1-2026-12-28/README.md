# Castelao v1: Gemma 4 E4B + layer-41 Galician adapter on galician_bench

Zero-shot, lm-eval 0.4.13, at most 1,000 items per task (±1.5 points). Adapter: LoRA r16 on the
layer-41 MLP, 3,000 steps on 3.1M tokens of CC0 Galician (`train_data/gl_cc0_200k`).

| task | base | + adapter | change |
|---|---|---|---|
| Belebele (reading) | 0.696 | 0.287 | **−0.409** |
| GalCoLA | 0.517 | 0.508 | −0.009 |
| OpenBookQA | 0.304 | 0.266 | −0.038 |
| Parafrases | 0.510 | 0.524 | +0.014 |
| PAWS | 0.636 | 0.594 | −0.042 |
| TruthfulQA MC1 | 0.279 | 0.308 | +0.029 |
| TruthfulQA MC2 | 0.382 | 0.418 | +0.036 |
| XNLI | 0.489 | 0.486 | −0.003 |
| XStoryCloze | 0.688 | 0.670 | −0.018 |

Held-out Galician text got easier (−0.265 bits/char) and every other language harder (+0.14–0.16).

**Reading.** Without Belebele the mean change is −0.4 points: the adapter neither helps nor hurts
understanding. Belebele collapses to near chance (0.25) because its answer is a bare letter after
"Answer:" (A/B/C/D), the other tasks score whole Galician sentences. The adapter, trained only on
running Galician text at the last layer, pulls probability away from such tokens. The language switch
cannot protect this case, since the input is Galician. The recipe needs a term that keeps the output
distribution close to the original model's outside Galician wording (see the next run).

## With the comparisons (same tasks and settings)

| task | Gemma 4 E4B | + gl41 | + gl41x4 (41,12,15,8) | Llama-3.1-Carballo 8B | Carballo-bloom 1.3B |
|---|---|---|---|---|---|
| Belebele | **0.696** | 0.287 | 0.230 | 0.253 | 0.228 |
| GalCoLA | 0.517 | 0.508 | 0.515 | 0.487 | 0.498 |
| OpenBookQA | 0.304 | 0.266 | 0.290 | 0.306 | 0.256 |
| Parafrases | 0.510 | 0.524 | 0.534 | **0.605** | 0.558 |
| PAWS | 0.636 | 0.594 | 0.553 | 0.641 | 0.523 |
| TruthfulQA MC1 | 0.279 | **0.308** | 0.256 | 0.235 | 0.251 |
| TruthfulQA MC2 | 0.382 | **0.418** | 0.370 | 0.332 | 0.358 |
| XNLI | 0.489 | 0.486 | 0.436 | 0.497 | 0.482 |
| XStoryCloze | 0.688 | 0.670 | 0.665 | 0.699 | 0.619 |
| mean of 9 | **0.500** | 0.451 | 0.428 | 0.451 | 0.419 |
| mean without Belebele | 0.476 | 0.472 | 0.452 | 0.475 | 0.443 |

**Reading.**
- Zero-shot, the original Gemma 4 E4B is the best model here, and it matches Llama-3.1-Carballo (8B,
  further trained on Galician) on the eight sentence-scored tasks.
- Every model trained further on Galician text, ours and both Carballo models, falls to chance on
  Belebele's letter answers. It is a format effect of training on running Galician text, not ours
  alone. (On Qwen 0.5B, a last-layer adapter cut the probability on the four letters after "Answer:"
  from 95% to 64%; `scripts/letter_mass.py`.)
- The four-MLP adapter is worse than layer 41 alone almost everywhere.
- Zero-shot letter answers are fragile; with a few solved examples in the prompt (few-shot) the
  format is shown, which is how galician_bench is often reported. Not run yet.
