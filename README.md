<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/banner-dark.svg">
    <img alt="Castelao: un modelo de linguaxe para o galego" src="docs/img/banner-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-0a8fd1"></a>
  <a href="https://huggingface.co/google/gemma-4-E4B-it"><img alt="Base: Gemma 4 E4B-it" src="https://img.shields.io/badge/base-Gemma%204%20E4B--it-4b5563"></a>
  <a href="https://github.com/Joel-Vazquez-Lopez/castelao/releases/tag/v1.0"><img alt="Release v1.0" src="https://img.shields.io/badge/release-v1.0-257de0"></a>
  <a href="https://huggingface.co/Jovaz/castelao-v1"><img alt="Hugging Face: Jovaz/castelao-v1" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Jovaz%2Fcastelao--v1-f2a600"></a>
  <img alt="Adapter: 99 MB" src="https://img.shields.io/badge/adapter-99%20MB-4b5563">
</p>

<p align="center">
  <a href="#results"><b>Results</b></a> ·
  <a href="#use"><b>Use</b></a> ·
  <a href="#how-we-got-here-2630-december-2026"><b>How we got here</b></a> ·
  <a href="#reproduce"><b>Reproduce</b></a> ·
  <a href="docs/model-card-v1.md"><b>Model card</b></a>
</p>

| **0.527** | **9 in 10** | **1.5%** | **99 MB** |
|:---:|:---:|:---:|:---:|
| galician_bench mean of 9<br>(Carballo-Instr3: 0.480) | answers in Galician<br>(Gemma alone: 15.5%) | answers stuck in a loop<br>(Carballo-Instr3: 46%) | adapter on top of Gemma 4 E4B,<br>runs on a laptop |

Castelao aims to be the strongest open language model for Galician. It is named after
Alfonso Daniel Rodríguez Castelao (1886–1950), the Galician writer and artist whose drawings
and captions are a master class in *retranca*.

**Status:** v1. Built on Kaggle's free GPUs (2× NVIDIA T4, 16 GB each): about 28 hours on that machine for the
whole project, of which the v1 adapter itself took 36 minutes of training. The final scoring ran on one H200
(about 4 GPU-hours). Single runs, zero-shot; see `results/` for every table.

## What Castelao v1 is

Google's Gemma 4 E4B chat model (`gemma-4-E4B-it`, Apache-2.0, small enough for a laptop) plus a
Galician **chat adapter**: a rank-16 LoRA on every MLP block (99 MB), trained on 4,816 Galician
conversations, loss on the reply only. `castelao/` switches the adapter on only when the conversation
is in Galician (GlotLID); in every other language the model is exactly the original Gemma.

## Results

**v1 against the strongest open Galician instruction model we know of**, Proxecto Nós's
Llama-3.1-Carballo-Instr3 (8B), scored with the same harness and settings: lm-eval 0.4.13, zero-shot, no chat
template, every item of each task (`results/full-2026-12-30/`; drift test in `results/v1-vs-carballo-instr-2026-12-29/`):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-dark.svg">
    <img alt="Dot plot of the nine galician_bench tasks: Castelao v1 has the highest mean (0.527) against Gemma 4 E4B-it (0.503) and Carballo-Instr3 (0.480), and leads Carballo on 6 of 9 tasks" src="docs/img/results-light.svg" width="860">
  </picture>
</p>

| | Gemma 4 E4B-it | **Castelao v1** | Carballo-Instr3 |
|---|---|---|---|
| galician_bench, mean of 9 multiple-choice tasks | 0.503 | **0.527** | 0.480 |
| Belebele (reading comprehension) | **0.846** | 0.817 | 0.479 |
| TruthfulQA mc1 / mc2 | 0.310 / 0.414 | **0.338 / 0.427** | 0.289 / 0.372 |
| Global PIQA, native-written (2-way) | 0.650 | **0.770** | 0.750 |
| answers in Galician (200 truthfulqa_gl questions, GlotLID) | 15.5% | 90.5% | **94.5%** |
| answers stuck repeating (distinct 4-grams < 70%) | — | **1.5%** | 46.0% |
| size | 8B stored, 4B effective | same + 99 MB | 8B |

- **Castelao v1 beats Carballo-Instr3 on the benchmarks** (0.527 vs 0.480; it leads on 6 of the 9 tasks) and is
  the more usable assistant: it answers in Galician 9 times in 10 and almost never loops, while almost half of
  Carballo-Instr3's answers fall into a loop.
- **What the adapter adds** is the language: Gemma's own chat model answers Galician questions in Galician only
  15.5% of the time. The tests rise slightly too (0.503 → 0.527).
- **Scoring note:** Gemma 4's `-it` tokenizer leaves out `<bos>`, so lm-eval runs without a chat template score it
  without its start token. Our earlier tables (v1 0.414–0.424) had this bug; `bench --add-bos` fixes it
  (`results/bos-fix-2026-12-30/`). Carballo's tokenizer adds `<bos>` by itself.
- The Carballo paper (Findings of ACL 2025) also reports four tasks where the model writes its answer
  (`docs/carballo-paper-suite.md`); our runs of three of them are in `results/full-2026-12-30/`.

## How we got here (26–30 December 2026)

The project started as a question: **where in a model does Galician live, and can training only those
parts teach it Galician more cheaply?** Each step below has its own folder in `results/` or `maps/`.

1. **A layer map** (`layermap/`). For eight skills (Galician,
   Spanish, Portuguese and English language, Galician culture, general knowledge, reasoning, following
   instructions) we switch off each of Gemma 4 E4B's 84 parts (42 layers × attention / MLP) in turn and
   measure how much each skill suffers compared with a contrast set. Galician language points to the
   MLPs of layers 41, 12, 15 and 8; the maps are stable between halves of the items (0.80 for
   Galician). First tried on Qwen 2.5 0.5B, then Gemma (`maps/`).
2. **A head map.** One level further down: the eight attention heads of layer 2, alone and in pairs
   (`maps/*heads-L2*`). Galician language is the most stable skill there (0.98), centred on heads 0
   and 5. Training only those heads is designed but not yet run.
3. **Does the map say where to train?** We trained the four mapped MLPs against three random sets of
   four, all else equal (`results/train-gl-lang-2026-12-28/`). **No:** the mapped set gained the least
   Galician. Switching a part off shows where a skill is *used*, not where training *helps*, the
   pattern Hase et al. (2023) found for fact editing. Layer 41 alone acts as a **language switch at the
   output**: more Galician, but English, Spanish and Portuguese all get worse.
4. **A language switch.** That led to Castelao's design: an adapter that is switched on only when the
   conversation is in Galician (GlotLID decides), so other languages stay exactly as Gemma had them
   (`castelao/`).
5. **Plain text is not enough.** The layer-41 adapter, trained on 3.1M tokens of CC0 Galician text, made
   Galician text easier for the model but barely changed the *language it answers in*: the chat model
   still answered Galician questions in Portuguese or Spanish most of the time (27.5% Galician, from
   15.5%; `results/v1-chat-2026-12-28/`). The choice of reply language comes from instruction tuning.
6. **Chat data is.** Training every MLP on 4,816 Galician conversations, loss on the reply only, raised
   Galician answers to 90.5% with almost no loops: **Castelao v1** (`results/v1-chat-round2-2026-12-29/`,
   `results/v1-final-2026-12-29/`).
7. **Against Carballo.** Same harness, same questions: v1 was the more usable assistant but seemed to trail on
   the multiple-choice tests (`results/v1-vs-carballo-instr-2026-12-29/`).
8. **Trying to close that gap**: steering, v2 data, weight blends, the v1 recipe on base Gemma, turning the
   adapter down (below). None moved the tests, which was the clue.
9. **The gap was a scoring bug.** On a new cluster (1× H200; `results/berzelius-v1-check-2026-12-30/` shows it
   reproduces Kaggle's numbers), base Gemma scored with the instruct tokenizer fell from 0.495 to 0.397 with no
   training at all: the `-it` tokenizer leaves out `<bos>`. Scored with it, on every item, v1 reaches 0.527
   against Carballo-Instr3's 0.480 (`results/bos-fix-2026-12-30/`, `results/full-2026-12-30/`).

The finding that may matter beyond Galician is step 3: a map of where a skill is used is not a map of
where to train it, and the clearest "language part" behaves like an output switch rather than a store
of knowledge.

**Tried and not adopted** (all in `results/`):

| attempt | outcome |
|---|---|
| a "system prompt" alone ("Responde sempre en galego.") | 89.5% Galician, but leaning on Portuguese and Spanish forms |
| activation steering towards Galician | at best 26.5% Galician |
| v2: more data, including short-answer sets | answers got short, Galician fell to 73.5% |
| blending the chat and base Gemma weights | no benchmark gain; more base weight meant more loops (scored before the `<bos>` fix) |
| the v1 recipe on base Gemma; the adapter at 25–75% strength | 93–96% Galician but longer, looser answers; no benchmark gain once scored with `<bos>` (`results/base-chat-2026-12-29/`, `results/strength-2026-12-30/`) |
| a plain-text adapter on one layer (layer 41, from the layer map) | text easier for the model, but does not make it answer in Galician |

**Compute.** Every run up to the final checks was a Kaggle notebook on 2× T4:

| stage | runs | GPU time |
|---|---|---|
| layer map and plain-text adapter training | 8 | ~10.6 h |
| v1 runs: adapters, chat rounds, comparisons | 4 | ~10.7 h |
| final checks, steering, v2, blends, Carballo-Instr3 | 7 | ~6.3 h |
| **total** | **19** | **~27.6 h** |

Times are from the notebooks' own logs (start-up and queueing excluded; failed starts included); the notebooks are in `kaggle/`.
The re-scoring on 30 December (reproduction check, strength sweep, `<bos>` fix, every-item benchmarks, writing
tasks) ran as 1-GPU Slurm jobs on one H200 (`slurm/`), about 4 GPU-hours in all.

## Reproduce

```bash
pip install -e ".[test,bench,serve]"
python -m scripts.train_text --n-train 200000 --out train_data/gl_cc0_200k   # CC0 text, decontaminated
python -m scripts.chat_data                                                  # Galician conversations
python -m layermap train --model google/gemma-4-E4B-it --revision main --chat-data train_data/gl_chat/train.jsonl \
    --all --kind mlp --steps 1300 --batch-size 2 --seq-len 512 --dtype float16 --device-map even \
    --grad-checkpoint --name chatmlp --out adapters
python -m layermap drift --model google/gemma-4-E4B-it --revision main --chat --adapter adapters/chatmlp.lora.pt \
    --prompts bench_tasks/drift_prompts_gl.jsonl --name chatmlp --out results/mine
python -m layermap bench --model google/gemma-4-E4B-it --revision main --adapter adapters/chatmlp.lora.pt --add-bos \
    --tasks belebele_glg_Latn,galcola_fixed,openbookqa_gl --include-path bench_tasks --name chatmlp --out results/mine
```

The Kaggle notebooks that ran each step are in `kaggle/`.

## Use

The v1 adapter is on Hugging Face as a standard PEFT model,
**[Jovaz/castelao-v1](https://huggingface.co/Jovaz/castelao-v1)**:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("google/gemma-4-E4B-it")
model = AutoModelForCausalLM.from_pretrained("google/gemma-4-E4B-it", dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "Jovaz/castelao-v1")
```

To use this repository's own loader (with the Galician-only switch), the adapter's original files
(`chatmlp.lora.pt` and `chatmlp.json`) are attached to this repository's `v1.0` release; put both in `adapters/`.

```python
from castelao import Castelao
from layermap.export import to_peft

to_peft("adapters/chatmlp.lora.pt", "adapters/chatmlp-peft")          # standard PEFT folder
bot = Castelao.from_pretrained("google/gemma-4-E4B-it", "adapters/chatmlp-peft", dtype="auto", device_map="auto")
bot.generate([{"role": "user", "content": "Cal é a festa máis antiga de Galicia?"}])   # adapter on
bot.generate([{"role": "user", "content": "What is the oldest festival in Galicia?"}])   # original model
```

## Data and licences

| data | licence | used for |
|---|---|---|
| `proxectonos/nos_gl_CC0` | CC0 | plain-text adapter |
| `proxectonos/oasst2_gl` | Apache-2.0 | chat adapter |
| `proxectonos/patrimonio_instruct` (Galician definitions) | CC BY 4.0 | chat adapter |
| galician_bench, Global PIQA, truthfulqa_gl | various open | evaluation only |

Every training file is checked against galician_bench (13-word overlaps), our own test questions and
the Retranca canary before use. Not used yet, by choice: Proxecto Nós's CC BY-SA instruction sets
(share-alike) and Galician Alpaca sets (OpenAI outputs).

## Evaluation and Retranca

Castelao will also be evaluated on [Retranca](https://github.com/Joel-Vazquez-Lopez/retranca), its
companion benchmark. Castelao must never be trained or tuned on Retranca test items. Every training
corpus is checked for the Retranca canary (defined in the Retranca repo) before use:
`scripts/check_canary.sh <file-or-dir>` fails if the canary appears anywhere in its input.

## Layout

| Folder | Holds |
|--------|-------|
| `layermap/` | the layer map, adapter training (`train`), benchmarks (`bench`), drift test (`drift`), steering (`steer`) |
| `castelao/` | the model with its language switch |
| `scripts/` | data builders and helpers |
| `bench_tasks/` | corrected galician_bench tasks and the drift questions |
| `probes/` | skill probes for the layer map |
| `maps/`, `results/` | layer maps and experiment results (small files only) |
| `kaggle/` | the notebooks that ran on Kaggle |
| `docs/` | design notes, the model card (the Hugging Face README) |
| `slurm/`, `configs/`, `eval/` | cluster jobs and configs for later, larger runs |

Data, adapters, model weights and checkpoints are never committed (see `.gitignore`). CI rejects
files over 5 MB and any file containing the Retranca canary.

## Licence

Code: Apache-2.0. Adapters: Apache-2.0 (Gemma 4 is Apache-2.0; the training data is CC0, Apache-2.0
and CC BY 4.0, whose attribution is listed above).
