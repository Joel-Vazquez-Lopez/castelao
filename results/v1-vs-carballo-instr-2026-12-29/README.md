# Castelao v1 vs Llama-3.1-Carballo-Instr3 (2026-12-29)

Carballo-Instr3 (Proxecto Nós, 8B, revision 546d2e16) has no chat template; it was prompted as "question + newline",
the format of its instruction data. Same 200 drift questions (greedy, 160 tokens) and same benchmarks
(zero-shot, at most 1,000 items, lm-eval 0.4.13) as Castelao.

| | Castelao v1 (gemma-4-E4B-it + chatmlp) | Carballo-Instr3 |
|---|---|---|
| Galician answers | 90.5% (91.5% with system prompt) | **94.5%** |
| answers stuck repeating (4-gram distinct ratio < 0.7) | **1.5%** | 46.0% |
| galician_bench, mean of 9 | 0.424 | **0.475** |
| without Belebele | 0.437 | **0.474** |
| Global PIQA, native-written (2-way) | 0.50 | **0.75** |
| Global PIQA, parallel (4-way) | 0.20 | **0.35** |
| size | ~8B stored, 4B effective; runs on a laptop | 8B |

Reading: Carballo-Instr3 wins the multiple-choice benchmarks and answers in Galician slightly more often.
Castelao wins as an assistant: almost half of Carballo's answers fall into a loop ("O seu nome é Elon, que?"
repeated), against 1.5% of Castelao's. The benchmark gap is mostly the cost of starting from Gemma's
*instruct* model, which scores 0.403 against base Gemma's 0.500 under log-likelihood scoring.
