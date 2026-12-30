"""Galician chat data for training the adapter to *reply* in Galician.

Only sources whose licences keep the adapter freely licensed:
  proxectonos/oasst2_gl          Apache-2.0   real assistant conversations (translated OpenAssistant)
  proxectonos/patrimonio_instruct CC BY 4.0   Galician heritage definitions (question -> answer)
With --share-alike (v2), also:
  proxectonos/gl_QA_bensculturais CC BY 4.0      heritage questions with short answers
  proxectonos/Dolly-gl            CC BY-SA 3.0   human-written instructions (translated Dolly)
  proxectonos/cpt_instruction_datasets gl_EGU_definicions  CC BY-SA 4.0  Galician encyclopaedia answers
An adapter trained on these is licensed CC BY-SA 4.0.
Anything sharing a 13-word sequence with galician_bench or Global PIQA, or matching a drift-test
question, is dropped.

    python -m scripts.chat_data                                         # v1 -> train_data/gl_chat/
    python -m scripts.chat_data --share-alike --out train_data/gl_chat_v2   # v2
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OASST = ("proxectonos/oasst2_gl", "0bf23629c3d16a49bc15cd30287e87352162ac0f", "oasst2_gl.jsonl")
PATRIMONIO = ("proxectonos/patrimonio_instruct", "2522c75de93330c19e080872e48c96cd02b360bf",
              "gl_bensculturais_definicions.jsonl")
BENS_QA = ("proxectonos/gl_QA_bensculturais", "abf57ed12511", "gl_bensculturais_QA.json")
DOLLY = ("proxectonos/Dolly-gl", "a8bffde3f8fb", "dolly.full.gl.csv")
EGU = ("proxectonos/cpt_instruction_datasets", "113040429179", "gl_EGU_definicions.jsonl")
PIQA = (("mrlbenchmarks/global-piqa-nonparallel", "7394a871c925"), ("mrlbenchmarks/global-piqa-parallel", "30377478a7bf"))


def _pair(q, a):
    q, a = (q or "").strip(), (a or "").strip()
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}] if q and a else None


def egu_conversations(rows):
    """'Question?\nAnswer...' -> one exchange."""
    out = []
    for r in rows:
        q, _, a = r["text"].partition("\n")
        c = _pair(q, a)
        if c:
            out.append(c)
    return out


def dolly_conversations(rows):
    return [c for c in (_pair(r["instruction"], r["response"]) for r in rows) if c]


def bens_qa_conversations(rows):
    return [c for c in (_pair(r["question"], r["answer"]) for r in rows) if c]


def piqa_texts():
    from datasets import load_dataset

    texts = []
    for repo, rev in PIQA:
        for d in load_dataset(repo, "glg_latn", split="test", revision=rev):
            texts.append(" ".join(str(d[k]) for k in d if k.startswith(("prompt", "solution")) and not k.startswith("eng")))
    return texts


def oasst_conversations(rows) -> list[list[dict]]:
    """One conversation per assistant message: the path from the tree's root down to it."""
    by_id = {r["message_id"]: r for r in rows}
    convs = []
    for r in rows:
        if r["role"] != "assistant":
            continue
        path, cur = [], r
        while cur is not None:
            path.append(cur)
            cur = by_id.get(cur["parent_id"]) if cur["parent_id"] else None
        path.reverse()
        msgs = [{"role": "user" if m["role"] == "prompter" else "assistant", "content": m["text"].strip()} for m in path]
        roles_ok = all(m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(msgs))
        if roles_ok and all(m["content"] for m in msgs):
            convs.append(msgs)
    return convs


def clean_conversations(convs, banned_grams, banned_prompts) -> tuple[list, dict]:
    from probes.build import _words
    from scripts.train_text import CANARY_ID, _norm

    banned_prompts = {_norm(p) for p in banned_prompts}
    kept, dropped = [], {"benchmark": 0, "prompt": 0}
    for c in convs:
        texts = [m["content"] for m in c]
        if any(CANARY_ID in t for t in texts):
            raise ValueError("Retranca canary found in the chat data")
        if any(_norm(m["content"]) in banned_prompts for m in c if m["role"] == "user"):
            dropped["prompt"] += 1
            continue
        if any(tuple(w[i : i + 13]) in banned_grams for t in texts for w in [_words(t)] for i in range(len(w) - 12)):
            dropped["benchmark"] += 1
            continue
        kept.append(c)
    return kept, dropped


def main() -> int:
    from huggingface_hub import hf_hub_download

    from probes.build import bench_texts, test_ngrams

    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "train_data" / "gl_chat"))
    p.add_argument("--definitions", type=int, default=3000, help="how many heritage definitions to mix in")
    p.add_argument("--oasst-repeat", type=int, default=2, help="real conversations count this many times")
    p.add_argument("--drift-prompts", default=str(ROOT / "bench_tasks" / "drift_prompts_gl.jsonl"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--share-alike", action="store_true", help="v2: add heritage QA, Dolly-gl and EGU (adapter becomes CC BY-SA)")
    p.add_argument("--bens-qa", type=int, default=800)
    p.add_argument("--dolly", type=int, default=100000, help="at most this many (all by default)")
    p.add_argument("--egu", type=int, default=4000)
    a = p.parse_args()

    def get(src):
        return hf_hub_download(src[0], src[2], repo_type="dataset", revision=src[1])

    oasst = oasst_conversations([json.loads(l) for l in open(get(OASST), encoding="utf-8")])
    defs = [[{"role": "user", "content": d["prompt"].strip()}, {"role": "assistant", "content": d["output"].strip()}]
            for d in map(json.loads, open(get(PATRIMONIO), encoding="utf-8")) if d["prompt"].strip() and d["output"].strip()]
    texts, checked = bench_texts()
    drift = [json.loads(l)["text"] for l in open(a.drift_prompts, encoding="utf-8")]
    grams = test_ngrams(texts + drift + piqa_texts())
    oasst, d1 = clean_conversations(oasst, grams, drift)
    defs, d2 = clean_conversations(defs, grams, drift)
    rng = random.Random(a.seed)
    rng.shuffle(defs)
    rows = [("oasst2_gl", c) for c in oasst] * a.oasst_repeat + [("patrimonio_instruct", c) for c in defs[: a.definitions]]
    extra = {}
    if a.share_alike:
        import csv

        loaders = {"gl_QA_bensculturais": (BENS_QA, "CC-BY-4.0", a.bens_qa,
                                           lambda f: bens_qa_conversations(json.load(open(f, encoding="utf-8")))),
                   "Dolly-gl": (DOLLY, "CC-BY-SA-3.0", a.dolly,
                                lambda f: dolly_conversations(csv.DictReader(open(f, encoding="utf-8")))),
                   "EGU": (EGU, "CC-BY-SA-4.0", a.egu,
                           lambda f: egu_conversations(map(json.loads, open(f, encoding="utf-8"))))}
        for name, (src, lic, n, load) in loaders.items():
            convs, dr = clean_conversations(load(get(src)), grams, drift)
            rng.shuffle(convs)
            rows += [(name, c) for c in convs[:n]]
            extra[name] = {"repo": src[0], "revision": src[1], "file": src[2], "licence": lic,
                           "available": len(convs), "used": min(n, len(convs)), "dropped": dr}
    rng.shuffle(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as fh:
        for src, c in rows:
            fh.write(json.dumps({"messages": c, "source": src}, ensure_ascii=False) + "\n")
    manifest = {"sources": {"oasst2_gl": {"repo": OASST[0], "revision": OASST[1], "licence": "Apache-2.0",
                                          "conversations": len(oasst), "repeat": a.oasst_repeat, "dropped": d1},
                            "patrimonio_instruct": {"repo": PATRIMONIO[0], "revision": PATRIMONIO[1], "licence": "CC-BY-4.0",
                                                    "file": PATRIMONIO[2], "available": len(defs), "used": min(a.definitions, len(defs)),
                                                    "dropped": d2}, **extra},
                "adapter_licence": "CC-BY-SA-4.0" if a.share_alike else "Apache-2.0",
                "rows": len(rows), "seed": a.seed, "decontam_checked": checked, "drift_prompts_excluded": a.drift_prompts}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "oasst": len(oasst), "defs": len(defs), "dropped": [d1, d2],
                      **{k: [v["used"], v["dropped"]] for k, v in extra.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
