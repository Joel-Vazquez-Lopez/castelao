# Castelao v1 re-scored on a new cluster (1× H200)

Same model (gemma-4-E4B-it @ 4ecc2ba + `adapters/chatmlp.lora.pt`), same 300 items per task, lm-eval 0.4.13,
float16; newer torch (2.16) and transformers (5.27) than the Kaggle run in `results/blend-2026-12-29/v1_300.bench.json`.

| task | this run | Kaggle 2×T4 | diff |
|---|---|---|---|
| Belebele | 0.383 | 0.383 | 0.000 |
| GalCoLA | 0.467 | 0.467 | 0.000 |
| OpenBookQA | 0.203 | 0.200 | +0.003 |
| Parafrases | 0.575 | 0.568 | +0.007 |
| PAWS | 0.587 | 0.603 | −0.017 |
| XNLI | 0.477 | 0.483 | −0.007 |
| XStoryCloze | 0.480 | 0.480 | 0.000 |
| TruthfulQA mc1 | 0.220 | 0.220 | 0.000 |
| TruthfulQA mc2 | 0.324 | 0.324 | 0.000 |
| **mean of 9** | **0.413** | **0.414** | −0.001 |
| Global PIQA non-parallel | 0.500 | 0.500 | 0.000 |
| Global PIQA parallel | 0.204 | 0.204 | 0.000 |

Every difference is well inside one standard error (about ±0.029 at 300 items), so results from this cluster
compare directly with the Kaggle ones. The benchmark itself took 1.6 minutes; the whole 1-GPU job took 15.6
minutes, 11 of them the test suite (now run before submitting instead of inside the GPU job).
