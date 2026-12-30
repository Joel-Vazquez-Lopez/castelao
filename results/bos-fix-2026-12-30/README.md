# The missing <bos>: every instruct-tokenizer benchmark was scored without Gemma's start token

`google/gemma-4-E4B-it`'s tokenizer does not add `<bos>` (its chat template writes it instead). lm-eval scores
multiple-choice tasks without a chat template, so the instruct model, Castelao v1 and chatbase (which borrows the
-it tokenizer) were all scored on inputs with no `<bos>`. lm-eval's `add_bos_token` does not reach this tokenizer;
`bench --add-bos` now sets the tokenizer's own `add_bos_token`. Same 300 items per task as before, lm-eval 0.4.13,
float16, 1× H200. The drift test uses the chat template, which already writes `<bos>`, so drift results stand.

| | mean of 9, before | **mean of 9, with `<bos>`** | Belebele, with `<bos>` |
|---|---|---|---|
| base Gemma + -it tokenizer (check) | 0.397 | **0.495** (= base Gemma's own 0.495) | 0.743 |
| gemma-4-E4B-it | 0.403 | **0.499** | 0.870 |
| **Castelao v1** | 0.414 | **0.517** | 0.860 |
| chatbase | 0.400 | **0.497** | 0.733 |
| chatbase at strength 0.5 | 0.405 | **0.507** | 0.797 |
| Carballo-Instr3 (its tokenizer adds `<bos>`) | — | **0.465** | 0.470 |

**Reading.** The check row recovers base Gemma's score exactly, so the fix is right. The earlier conclusion that
chat training costs benchmark score was an artefact of the missing token. With it, Castelao v1 scores 0.517 on
these items against Carballo-Instr3's 0.465. Still to do before claiming it: all items (no 300 limit) for both.
