# Probe sets (version 1)

Built by `python probes/build.py --out probes/data --n 200`. The data stays out of git
(`probes/data/` is ignored); `probes/data/MANIFEST.json` records sources, licences, counts and the
decontamination check. Copy `probes/data/` to the cluster with rsync before running a map there.

| skill | skill half | contrast half | source (licence) |
|-------|-----------|---------------|------------------|
| gl_lang, es_lang, pt_lang, en_lang | the sentence in that language | the same sentence in one of the other three (rotating) | Tatoeba (CC BY 2.0 FR); most groups reach Portuguese/English through Spanish |
| gl_culture (v2) | half "X naceu en" / "«obra» é unha obra de" for Galician people and works, half "«sitio» atópase en" → concello for Galician churches, monuments, castles, beaches, mountains… | the same templates for non-Galician people, works and sites | Wikidata (CC0); sites fetched via the QLever mirror when WDQS rate-limits |
| general_knowledge | the same templates, non-Galician facts | the same prompts with another item's answer | Wikidata (CC0) |
| reasoning | GSM8K word problem → final number | "Repeat the number: N" → N | GSM8K train (MIT) |
| instructions | instruction → first reply (≤400 chars) | the reply with no instruction | proxectonos/oasst2_gl (Apache 2.0); 151 pairs, all there are |

Items sharing a 13-word n-gram with any galician_bench evaluation file are dropped. Wikidata
answers are cached in `probes/data/raw/` because the public endpoint may allow one query a minute.

Culture v1 (people and works only, 2026-12-26) is kept in `probes/data/v1/` for comparison; the first
Gemma 4 E4B map used it. Sites whose name contains the answer, or that are listed in two places, are dropped.
