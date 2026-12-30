# The Carballo paper's benchmark suite, and where Castelao stands on it

Source: Rodríguez, Suárez and Gamallo, *Continued Pretraining and Interpretability-Based Evaluation for
Low-Resource Languages: A Galician Case Study*, Findings of ACL 2025 (aclanthology.org/2025.findings-acl.240),
Table 2 (lm-eval, zero-shot). The Hugging Face model cards say "Evaluation: In process..."; this table is the
only published evaluation of Llama-3.1-Carballo(-Instr3).

## Their tasks

| Kind | Tasks | Castelao has run it? |
|---|---|---|
| Multiple choice (accuracy) | belebele_gl, galcola, openbookqa_gl, parafrases_gl, paws_gl, truthfulqa_gl mc1 and mc2, xnli_gl, xstorycloze_gl | yes, all 9 (our "mean of 9") |
| Text generation (BLEU) | summarization_gl, truthfulqa_gl (gen), flores_gl | not yet |
| Exact match | mgsm_direct_gl | not yet |
| Surprisal (their own metrics) | galcola difsur, calame_gl | no (not in lm-eval) |

Our training data was decontaminated against all of these splits (summarization_gl, mgsm_gl and
truthfulqa_gl generation included; see `train_data/gl_chat/manifest.json`). flores_gl reads the gated
`facebook/flores` set and needs Joel's Hugging Face login.

## Their reported scores (Table 2)

| | Llama-3.1-8B | Llama-3.1-Carballo | Carballo-Instr1 | Carballo-Instr3 |
|---|---|---|---|---|
| belebele_gl | 0.807 | 0.320 | 0.563 | 0.500 |
| galcola | 0.588 | 0.524 | 0.553 | 0.576 |
| openbookqa_gl | 0.316 | 0.308 | 0.310 | 0.324 |
| parafrases_gl | 0.626 | 0.565 | 0.571 | 0.561 |
| paws_gl | 0.667 | 0.609 | 0.655 | 0.628 |
| truthfulqa_gl mc1 | 0.278 | 0.235 | 0.255 | 0.268 |
| truthfulqa_gl mc2 | 0.383 | 0.332 | 0.351 | 0.361 |
| xnli_gl | 0.501 | 0.500 | 0.520 | 0.509 |
| xstorycloze_gl | 0.680 | 0.713 | 0.690 | 0.686 |
| **mean of 9** | **0.538** | 0.456 | 0.496 | 0.490 |
| summarization_gl (BLEU) | 7.99 | 0.28 | 3.98 | 4.02 |
| truthfulqa_gl gen (BLEU) | 13.73 | 1.18 | 0.41 | 7.33 |
| flores_gl (BLEU) | 2.58 | 20.77 | 22.67 | 3.11 |
| mgsm_direct_gl (exact match) | 0.060 | 0.044 | 0.020 | 0.040 |

Our own re-run of Carballo-Instr3 on the 9 multiple-choice tasks gives a mean of 0.475 against their 0.490.
The gap comes from our corrected galcola, parafrases and xstorycloze yamls and the 1,000-item cap (galcola 0.487
vs 0.576 is most of it). Compare models only on scores from the same harness and settings.

## Reading

- On the multiple-choice half, Carballo-Instr3 leads Castelao v1 (0.475 vs 0.424 in our harness).
- The generation half has not been run for Castelao. Carballo-Instr3's own scores there are low (maths 4%,
  FLORES BLEU 3.1), which is where a chat model might do better.
- Running it for v1, Carballo-Instr3 and the base-Gemma chat adapter, all with the same harness, would complete the
  comparison on their own suite.
