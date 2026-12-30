# Blending base and instruct Gemma under the v1 adapter (2026-12-29): no benchmark gain

Weights (1 - a) * gemma-4-E4B-it + a * gemma-4-E4B (`--blend`), v1 chat adapter (chatmlp) on top.
galician_bench on the first 300 items per task (so v1 is rescored on the same items); drift: 200 questions.

| | share of base | galician_bench mean of 9 (300 items) | Global PIQA native | Galician answers | answers stuck repeating |
|---|---|---|---|---|---|
| v1 | 0 | **0.414** | 0.50 | 90.5% | 1.5% |
| blend30 | 0.3 | 0.396 | 0.52 | 92.5% | **0.5%** |
| blend50 | 0.5 | 0.392 | 0.51 | **93.5%** | 15.5% |
| blend70 | 0.7 | 0.383 | 0.51 | 90.0% | 93.5% |

Reading: blending does not bring back base Gemma's benchmark score; every blend is slightly *lower* than
v1 (the adapter was trained on the instruct weights, and a mix is neither model). More base weight makes the
model loop, until at 70% almost every answer is a loop ("Non, non, non, ..."). blend30 is a small chat
improvement (92.5% Galician, fewer loops) at a small benchmark cost. Not adopted.
