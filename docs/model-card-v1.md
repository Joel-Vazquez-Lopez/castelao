---
license: apache-2.0
language:
- gl
base_model: google/gemma-4-E4B-it
library_name: peft
pipeline_tag: text-generation
tags:
- galician
- galego
- lora
- peft
- gemma
datasets:
- proxectonos/oasst2_gl
- proxectonos/patrimonio_instruct
---

# Castelao v1

*Un modelo de linguaxe para o galego.*

Castelao v1 is a Galician chat adapter for Google's **Gemma 4 E4B** (`google/gemma-4-E4B-it`): a rank-16
LoRA on every MLP block (99 MB), trained on 4,816 openly licensed Galician conversations with the loss on the
reply only. It is small enough to run on a laptop. It is named after Alfonso Daniel Rodríguez Castelao
(1886–1950), the Galician writer and artist.

The whole project, from mapping where Galician lives inside the model to the final adapter, ran on Kaggle's free
GPUs (2× NVIDIA T4); the adapter itself took 36 minutes to train. Code, data builders and every result:
**https://github.com/Joel-Vazquez-Lopez/castelao**

## Results

Against Proxecto Nós's **Llama-3.1-Carballo-Instr3** (8B), the strongest open Galician instruction model we
know of, with the same harness and settings for every model: lm-eval 0.4.13, zero-shot, no chat template, every
item of each task, single runs.

| | Gemma 4 E4B-it | **Castelao v1** | Carballo-Instr3 |
|---|---|---|---|
| galician_bench, mean of 9 multiple-choice tasks | 0.503 | **0.527** | 0.480 |
| Belebele (reading comprehension) | **0.846** | 0.817 | 0.479 |
| TruthfulQA mc1 / mc2 | 0.310 / 0.414 | **0.338 / 0.427** | 0.289 / 0.372 |
| Global PIQA, native-written | 0.650 | **0.770** | 0.750 |
| answers in Galician (200 questions, GlotLID) | 15.5% | 90.5% | **94.5%** |
| answers stuck repeating (distinct 4-grams < 70%) | — | **1.5%** | 46.0% |
| parameters | 8B stored, 4B effective | same + 99 MB adapter | 8B |

![Dot plot of the nine galician_bench tasks: Castelao v1 has the highest mean (0.527) against Gemma 4 E4B-it (0.503) and Carballo-Instr3 (0.480)](https://raw.githubusercontent.com/Joel-Vazquez-Lopez/castelao/main/docs/img/results-light.svg)

Per task (± one standard error): Belebele 0.817 ± 0.013, GalCoLA 0.506, OpenBookQA 0.316, Parafrases 0.575,
PAWS 0.626, XNLI 0.488, XStoryCloze 0.653, TruthfulQA mc1 0.338, mc2 0.427. Carballo-Instr3 leads on
OpenBookQA, XNLI and XStoryCloze; Castelao v1 leads on the other six.

**What the adapter adds.** Gemma's own chat model already scores well on the multiple-choice tests but answers
Galician questions in Galician only 15.5% of the time (mostly Portuguese or Spanish). Castelao v1 answers in
Galician 90.5% of the time, almost never loops, and scores slightly higher on the tests (0.503 → 0.527).

**Scoring note.** Gemma 4's `-it` tokenizer does not add `<bos>` by itself (its chat template writes it), so
lm-eval runs without a chat template score it without its start token, which costs about 0.1. All Gemma numbers
above were scored with `<bos>` (`python -m layermap bench --add-bos` in the code repository); Carballo's
tokenizer adds it by itself.

The Carballo paper (Rodríguez, Suárez & Gamallo, Findings of ACL 2025) reports 0.490 for Carballo-Instr3 on the
same 9 tasks with its own harness; our re-run gives 0.480, with corrected task files for GalCoLA, Parafrases and
XStoryCloze. Compare models only on scores from the same harness and settings.

## How to use

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "google/gemma-4-E4B-it"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "Jovaz/castelao-v1")

messages = [{"role": "user", "content": "Cal é a festa máis antiga de Galicia?"}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
out = model.generate(**ids, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

The code repository also has `castelao.Castelao`, which switches the adapter on only when the conversation is in
Galician (GlotLID), so every other language gets exactly the original Gemma.

## Training

- **Base:** `google/gemma-4-E4B-it` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`.
- **Adapter:** LoRA rank 16, alpha 32, on the gate, up and down projections of all 42 MLP blocks; attention
  untouched.
- **Data:** 4,816 Galician conversations: `proxectonos/oasst2_gl` (Apache-2.0, 1,121 conversations, seen twice)
  and 3,000 definitions from `proxectonos/patrimonio_instruct` (CC BY 4.0). Every file was checked against the
  evaluation sets (13-word overlaps) before use.
- **Run:** 1,300 steps, batch 2, 512 tokens, learning rate 2e-4, AdamW, float16, loss on the assistant reply only;
  36 minutes on 2× T4.

## Writing tasks

Not like-for-like, so kept out of the main table: Castelao v1 was scored on every item (with `<bos>`), Carballo on
the first 200 items of each task (Llama's tokenizer adds `<bos>` by itself).

| | **Castelao v1** (every item) | Carballo-Instr3 (200 items) |
|---|---|---|
| Summarisation, ROUGE-1 | **0.245** | 0.170 |
| TruthfulQA open answers, BLEU acc | **0.509** | 0.465 |
| TruthfulQA open answers, ROUGE-1 acc | 0.513 | **0.605** |
| MGSM maths, exact match | 0.056 | 0.000 |

MGSM direct is near zero for every model, as in the Carballo paper: models rarely answer with a bare number.

## Limitations

- A 4B-effective model: it makes factual mistakes and can be confidently wrong, in Galician as in any language.
- Galician answers can still borrow Spanish or Portuguese forms; about 1 answer in 10 is not in Galician.
- All scores are single runs, zero-shot. The writing tasks of the Carballo paper are not in the table above;
  see *Writing tasks* below. Translation (FLORES) was not run.
- Not evaluated for safety beyond Gemma's own tuning. Do not use it for medical, legal or other high-stakes
  advice.

## Author

Joel Vázquez López.

## Licence and attribution

Apache-2.0, like Gemma 4. The training data includes `proxectonos/patrimonio_instruct` by Proxecto Nós, under
CC BY 4.0, and `proxectonos/oasst2_gl` (Apache-2.0), a Galician translation of OpenAssistant's OASST2.
