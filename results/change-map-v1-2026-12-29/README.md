# Where did v1's training actually put its changes? (2026-12-29)

`adapters/chatmlp.lora.pt` (Castelao v1: LoRA r16, alpha 32, on all 42 MLPs of gemma-4-E4B-it, 1,300 steps of
Galician chat data). For each layer, the size of the weight change the adapter adds: the Frobenius norm of
(alpha/rank)·B·A summed over gate, up and down projections. No GPU needed. All 42 MLPs have the same shape, so the
sizes are comparable across layers.

| | layers | change |
|---|---|---|
| largest | 0, 2, 1, 3, 40, 6, 5, 4, 38, 7 | 13.6 to 10.0 |
| smallest | 17, 14, 24, 16, 23, 18, 19, 21, 20, 22 | 7.9 to 6.8 |

Shape: a **U**. Training changed the first layers (0 to 8) and the last ones (34 to 40) most, and the middle
(14 to 24) least; layer 22 changed least of all.

**Reading.**
- Left free to change every MLP, the Galician chat training concentrated its changes at the entry and the exit
  and left the middle mostly alone, which fits a picture of language handled at the edges around a shared core.
- It disagrees with the gradient ranking measured from the layer-41 adapter (`results/grow-step1-2026-12-29/`),
  which pulled hardest on 20 to 22, the layers v1 changed least (Spearman −0.27, p = 0.09 over the 41 shared
  layers). The two measure different things from different starting points: where the loss pulls at the start,
  given only layer 41, against where 1,300 steps of training ended up.
- Caveats: a weight change's size is not its effect (a small change in one place can matter more than a large one
  elsewhere); one training run; LoRA sizes also depend on the learning rate and initialisation, which were the same
  for every layer here.

**Next.** Train only the edges (MLPs 0 to 8 and 34 to 41) against only the middle, at the same size, and
measure Galician answers and benchmark scores. If the edges alone give most of v1, the change map found a
post-training area in advance of a full run.
