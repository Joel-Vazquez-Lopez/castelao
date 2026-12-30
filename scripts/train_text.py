"""Galician training text for the layer-map check, from proxectonos/nos_gl_CC0 (CC0 sentences).

    python scripts/train_text.py --out train_data/gl_cc0 --n-train 60000 --n-heldout 2000

Drops sentences that share a 13-word n-gram with a galician_bench evaluation file or that equal a
probe item; refuses to write anything that carries the Retranca canary. Writes train.jsonl,
heldout.jsonl and MANIFEST.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from layermap.probes import CANARY_ID  # noqa: E402  (one copy, split so the repo guard stays green)
DATASET = "proxectonos/nos_gl_CC0"
MIN_CHARS = 20


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def clean_and_split(lines, banned_grams, banned_exact, n_train: int, n_heldout: int, seed: int):
    """(train, heldout, dropped counts) after removing short lines, benchmark overlaps and probe items."""
    from probes.build import _words

    banned_exact = {_norm(t) for t in banned_exact}
    seen, kept, dropped = set(), [], {"short": 0, "benchmark": 0, "probe": 0}
    for line in lines:
        t = line.strip()
        if CANARY_ID in t:
            raise ValueError("Retranca canary found in the training text")
        if not t or _norm(t) in seen:
            continue
        seen.add(_norm(t))
        if len(t) < MIN_CHARS:
            dropped["short"] += 1
            continue
        if _norm(t) in banned_exact:
            dropped["probe"] += 1
            continue
        w = _words(t)
        if any(tuple(w[i : i + 13]) in banned_grams for i in range(len(w) - 12)):
            dropped["benchmark"] += 1
            continue
        kept.append(t)
    if len(kept) < n_train + n_heldout:
        raise ValueError(f"only {len(kept)} usable sentences for {n_train} + {n_heldout}")
    random.Random(seed).shuffle(kept)
    return kept[:n_train], kept[n_train : n_train + n_heldout], dropped


def main() -> int:
    from huggingface_hub import HfApi, hf_hub_download

    from layermap.probes import load_probes
    from probes.build import bench_texts, test_ngrams

    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "train_data" / "gl_cc0"))
    p.add_argument("--n-train", type=int, default=60000)
    p.add_argument("--n-heldout", type=int, default=2000)
    p.add_argument("--probes", nargs="+", default=[str(ROOT / "probes" / "data")])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    info = HfApi().dataset_info(DATASET)
    files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".txt"))
    lines = []
    for f in files:
        path = hf_hub_download(DATASET, f, repo_type="dataset", revision=info.sha, local_dir=out / "raw")
        lines += Path(path).read_text(encoding="utf-8").splitlines()
    texts, checked = bench_texts()
    exact = {i.target.strip() for d in a.probes for items in load_probes(d).values() for i in items}
    exact |= {i.prompt.strip() for d in a.probes for items in load_probes(d).values() for i in items if i.prompt.strip()}
    train, held, dropped = clean_and_split(lines, test_ngrams(texts), exact, a.n_train, a.n_heldout, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("heldout", held)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for t in rows:
                fh.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    manifest = {"source": DATASET, "revision": info.sha, "licence": "CC0-1.0", "files": files,
                "lines": len(lines), "train": len(train), "heldout": len(held), "dropped": dropped,
                "decontam_checked": checked, "probe_dirs": a.probes, "seed": a.seed}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("lines", "train", "heldout", "dropped")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
