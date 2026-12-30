# Castelao v2 chat adapter (2026-12-29): not better than v1

chatmlp2: LoRA r16 on all MLPs of gemma-4-E4B-it, 2,600 steps × 2 on train_data/gl_chat_v2 (13,255 conversations:
v1 data + heritage QA, Dolly-gl, 4,000 EGU encyclopaedia answers). Adapter licence CC BY-SA 4.0.

| | v1 (chatmlp) | v2 (chatmlp2) | v2 + system prompt |
|---|---|---|---|
| Galician answers (GlotLID) | **90.5%** | 73.5% | 81.5% |
| Galician among answers of 60+ characters | **95.6%** | 89.2% | 93.8% |
| median answer length | **143 chars** | 61 | 57 |
| answers stuck repeating | **1.5%** | 4.0% | 2.5% |
| galician_bench mean of 9 | 0.424 | 0.429 | – |

Reading: the extra data made answers *shorter* (many are one word: "Negra.", "Si.", "Elon Musk."), which
GlotLID cannot place, and let some Spanish forms in ("Alemania", "año"). Benchmarks are unchanged (+0.005,
noise). Probable cause: the short-answer sources (heritage QA, many Dolly items) taught terseness. v1 stays
the candidate; a v3 would filter replies under ~200 characters rather than add more sources.
