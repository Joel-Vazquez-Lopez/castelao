# Does training the mapped parts beat training random parts? (Galician language, Gemma 4 E4B)

LoRA (rank 16) on the MLPs only; everything else frozen. 1,100 steps × 2 × 512 tokens (1.13M tokens of
CC0 Galician sentences, proxectonos/nos_gl_CC0), same text, order and start for every condition.
2× T4, float16, even GPU split, gradient checkpointing. Changes in bits per character on held-out
items (lower = better). One run per condition, so no error bars.

| condition | MLPs | gl_lang | held-out Galician text | reasoning | mean of other skills |
|---|---|---|---|---|---|
| mapped | 41, 12, 15, 8 | −0.217 | −0.191 | +1.877 | +0.284 |
| random 1 | 9, 39, 4, 19 | −0.362 | −0.277 | +0.891 | +0.165 |
| random 2 | 3, 5, 26, 11 | −0.235 | −0.182 | +0.217 | +0.062 |
| random 3 | 18, 40, 37, 9 | −0.248 | −0.226 | +1.107 | +0.177 |
| all MLPs | 42 | −0.498 | −0.413 | +2.648 | +0.528 |

**Reading.** No. The mapped MLPs gained the least Galician of the four sets of four (on gl_lang; on
held-out text they were close to random 2) and hurt reasoning more than any random set. Ablation says
where Galician is *used*; it did not say where training *helps*, which is the pattern Hase et al.
(2023) found for fact editing. A likely part of it: layer 41 is the last MLP, so changing it shifts
every output, including the reasoning items. Training all MLPs gains most and costs most.

Full per-skill numbers (skill and contrast) are in the .json files; the adapters were not kept here.

## Follow-up: is it layer 41? (same settings, 1,100 steps)

| condition | MLPs | gl_lang | held-out Galician text | en / es / pt skill | reasoning |
|---|---|---|---|---|---|
| mapped | 41, 12, 15, 8 | −0.217 | −0.191 | −0.04 / −0.04 / −0.03 | +1.877 |
| without 41 | 12, 15, 8 | −0.116 | −0.106 | −0.01 / −0.01 / −0.01 | +0.257 |
| 41 alone | 41 | −0.283 | −0.232 | +0.14 / +0.12 / +0.12 | +0.670 |

**Reading.** Layer 41 alone gives more Galician than all four mapped MLPs, and more than two of the
three random sets of four, but it does so by pushing every output toward Galician: English, Spanish
and Portuguese all get worse (and so does the Galician contrast side, +0.119). It acts like a language
switch at the output, not as added knowledge. Layers 12, 15 and 8 add little Galician and cost little.
Reasoning damage is not explained by 41 alone (41 + the other three hurt far more than either part),
and the reasoning numbers swing a lot between runs, so they are the least reliable column here.
