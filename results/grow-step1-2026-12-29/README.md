# Greedy layer growth, step 1: where does the Galician chat data pull, given layer 41? (2026-12-29)

Starting point: `chat41`, the v1 chat recipe on the layer-41 MLP only (41% Galician answers, against 90.5% for
all 42 MLPs). With it switched on, `layermap grow` measured the gradient of every other MLP's weights on the
reply-only loss of 64 Galician conversations (gemma-4-E4B-it, float16, 2× T4, 49 s). All MLPs have the same
size (78.6M weights), so the ranking by gradient per weight equals the ranking by gradient norm.

| rank | MLP | gradient per weight (×10⁻⁴) |
|---|---|---|
| 1 | **22** | 6.79 |
| 2 | **21** | 6.68 |
| 3 | **20** | 5.94 |
| 4 | 40 | 5.81 |
| 5 | 19 | 5.30 |
| 6 | 34 | 5.25 |
| … | | |
| 23 | 15 | 4.09 |
| 34 | 12 | 3.65 |
| 41 (last) | 8 | 2.91 |

Full list in `grow_chat41.grow.json`.

**Reading.**
- The pull is strongest in a contiguous block in the middle of the network, layers 19 to 22, not in the
  layers next to 41. So greedy growth would not simply train "the last k layers": it points somewhere the
  simple baseline would reach only after about 20 layers.
- The ablation map's other Galician layers (12, 15, 8) rank low; layer 8 ranks last. Where switching a part off
  hurts Galician and where the chat loss wants change are different places, consistent with the
  mapped-vs-random training result (`results/train-gl-lang-2026-12-28/`).
- The spread is modest (largest/smallest ≈ 2.3×), and this is one measurement on 64 conversations with no
  baseline without the adapter. Gradient size can also drift with depth for reasons unrelated to Galician.

**Next (after the quota reset).** Train 41 + 22 (and 41 + 22 + 21 ...) with the v1 recipe and measure Galician
answers, against 41 + 40 (the "last layers" baseline) at the same size. If 41 + 22 beats 41 + 40, the gradient
is choosing better than position.
