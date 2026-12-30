# Castelao v1 chat, round 2: replying in Galician

Same 200 Galician questions (proxectonos/truthfulqa_gl), gemma-4-E4B-it, greedy, 160 new tokens,
GlotLID per answer. Chat adapters: LoRA r16, 1,300 steps × 2 on 4,816 Galician conversations
(oasst2_gl + heritage definitions; 790k reply tokens learned, the prompts not).

| | Galician | Portuguese | Spanish | median answer length |
|---|---|---|---|---|
| gemma-4-E4B-it | 15.5% | 58.5% | 26.0% | – |
| + plain-text adapter, layer 41 (round 1) | 27.5% | 50.5% | 21.5% | – |
| + system prompt "Responde sempre en galego." | 89.5% | 7.5% | 3.0% | 619 chars |
| + chat adapter, layer 41 | 41.0% | 37.5% | 21.5% | 608 chars |
| + chat adapter, all MLPs (no system prompt) | **90.5%** | 5.0% | 4.0% | 143 chars |

**Reading (from the numbers and from reading answers side by side):**
- A system prompt alone gets Gemma to Galician 89.5% of the time. Any adapter has to beat that.
- Training on conversations works where plain text did not; on all MLPs it matches the system prompt
  without needing one. On layer 41 alone it is not enough: choosing the reply language needs more
  of the model than the last MLP.
- The two differ in kind. With the system prompt, Gemma's Galician leans on Portuguese and Spanish
  forms ("baseia-se", "entrenado", "Pelo contrario", "cantidad"). The chat adapter's Galician reads
  cleaner but its answers are about four times shorter (the training replies are short), and not
  free of errors ("suxertas").
- Which one Galician speakers prefer is a question for people, not GlotLID: a blind comparison by
  native speakers is the next real test. Not yet tried: adapter + system prompt together, and
  training replies of normal length.
