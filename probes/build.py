"""Build the version-1 layer-map probe sets from openly licensed sources.

    python probes/build.py --out probes/data --n 200

Sources: Tatoeba (CC BY 2.0 FR) for parallel sentences; Wikidata (CC0) for Galician and general
facts and places; GSM8K train (MIT) for reasoning; proxectonos/oasst2_gl (Apache 2.0) for instructions.
Items sharing a 13-word n-gram with a galician_bench test split are dropped.
"""
from __future__ import annotations

import argparse
import bz2
import collections
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from layermap.probes import ProbeItem, load_probes  # noqa: E402

LANGS = {"glg": "gl_lang", "spa": "es_lang", "por": "pt_lang", "eng": "en_lang"}
TATOEBA = "https://downloads.tatoeba.org/exports/per_language"
WIKIDATA = "https://query.wikidata.org/sparql"
QLEVER = "https://qlever.cs.uni-freiburg.de/api/wikidata"  # mirror of Wikidata (CC0), for when WDQS rate-limits
SPARQL_ENDPOINT = WIKIDATA
PREFIXES = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> "
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX wikibase: <http://wikiba.se/ontology#> ")
# Places people visit and talk about: church, monument, castle, archaeological site, beach, monastery,
# museum, bridge, park, mountain, lake, cemetery, cathedral, chapel, palace, lighthouse, tower
SITE_TYPES = ["Q16970", "Q4989906", "Q23413", "Q839954", "Q40080", "Q44613", "Q33506", "Q12280", "Q22698",
              "Q8502", "Q23397", "Q39614", "Q2977", "Q108325", "Q16560", "Q39715", "Q12518"]
GALICIAN_CONCELLO = "Q2276925"
UA = "layermap-probe-builder/0.1 (research tool)"
GENERAL_COUNTRIES = ["Q142", "Q38", "Q183", "Q145", "Q30", "Q17", "Q159", "Q148"]  # FR IT DE UK US JP RU CN
BENCH = ["belebele_gl", "galcola", "openbookqa_gl", "parafrases_gl", "PAWS-gl", "summarization_gl",
         "truthfulqa_gl", "xnli_gl", "xstorycloze_gl", "mgsm_gl"]


# ---------- pure functions (tested) ----------

def four_way_groups(links: dict[tuple[str, str], dict[int, set[int]]]) -> list[dict]:
    """Galician sentences with a Spanish, Portuguese and English translation, directly or via one pivot."""
    L = lambda a, b: links.get((a, b), {})  # noqa: E731
    out = []
    for g in sorted(set(L("glg", "spa")) | set(L("glg", "por")) | set(L("glg", "eng"))):
        spa = sorted(L("glg", "spa").get(g, ()))
        eng_d, por_d = sorted(L("glg", "eng").get(g, ())), sorted(L("glg", "por").get(g, ()))
        if not spa:
            continue
        s = spa[0]
        eng = eng_d or sorted(L("spa", "eng").get(s, ()))
        if not eng:
            continue
        por = por_d or sorted(L("spa", "por").get(s, ())) or sorted(L("eng", "por").get(eng[0], ()))
        if not por:
            continue
        out.append({"glg": g, "spa": s, "por": por[0], "eng": eng[0], "pivot": not (eng_d and por_d)})
    return out


def language_sets(groups: list[dict], sentences: dict[int, str]) -> dict[str, list[ProbeItem]]:
    """Per language: its sentence of each group (skill) and one other language's, rotating (contrast)."""
    codes = list(LANGS)
    sets = {}
    for code, skill in LANGS.items():
        others = [c for c in codes if c != code]
        items = []
        for k, g in enumerate(groups):
            items.append(ProbeItem(f"{skill}-s{g['glg']}", skill, "skill", "", sentences[g[code]]))
        for k, g in enumerate(groups):
            o = others[k % len(others)]
            items.append(ProbeItem(f"{skill}-c{g['glg']}", skill, "contrast", "", sentences[g[o]]))
        sets[skill] = items
    return sets


def mentions_galicia(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def site_facts(rows: list[dict]) -> list[tuple[str, str, str]]:
    """("site", name, place) from query rows; drops sites whose name gives the place away, and sites
    listed in more than one place."""
    places = collections.defaultdict(set)
    for r in rows:
        places[r["sL"]].add(r["cL"])
    return [("site", name, next(iter(ps))) for name, ps in places.items()
            if len(ps) == 1 and next(iter(ps)).lower() not in name.lower()]


def culture_mix(people: list, sites: list, n: int) -> list:
    """n facts: half sites (fewer if there are not enough), the rest people and works."""
    k = min(n // 2, len(sites))
    return people[: n - k] + sites[:k]


def shuffled_contrast(items: list[ProbeItem], seed: int = 0) -> list[ProbeItem]:
    """Same prompts, each with another item's answer (never its own, nor an identical one)."""
    rng = random.Random(seed)
    targets = [i.target for i in items]
    for _ in range(1000):
        perm = targets[:]
        rng.shuffle(perm)
        if all(p != t for p, t in zip(perm, targets)):
            break
    else:
        raise ValueError("cannot shuffle answers so that each differs (too many identical answers)")
    return [ProbeItem(f"{i.id}-shuf", i.skill, "contrast", i.prompt, p) for i, p in zip(items, perm)]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def test_ngrams(texts, n: int = 13) -> set[tuple[str, ...]]:
    grams = set()
    for t in texts:
        w = _words(t)
        grams.update(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return grams


test_ngrams.__test__ = False  # not a pytest test


def decontaminate(items: list[ProbeItem], grams: set, n: int = 13) -> tuple[list[ProbeItem], list[str]]:
    kept, dropped = [], []
    for it in items:
        if test_ngrams([it.prompt + " " + it.target], n) & grams:
            dropped.append(it.id)
        else:
            kept.append(it)
    return kept, dropped


def write_probes(sets: dict[str, list[ProbeItem]], out_dir, manifest: dict) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for skill, items in sets.items():
        with open(out / f"{skill}.jsonl", "w", encoding="utf-8") as f:
            for i in items:
                f.write(json.dumps(i.__dict__, ensure_ascii=False) + "\n")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    load_probes(str(out))  # validate what was written


# ---------- fetching (network) ----------

def _get(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
            f.write(r.read())
    return dest


def _links(raw: Path, a: str, b: str) -> dict[int, set[int]]:
    d = collections.defaultdict(set)
    path = _get(f"{TATOEBA}/{a}/{a}-{b}_links.tsv.bz2", raw / f"{a}-{b}_links.tsv.bz2")
    for line in bz2.open(path, "rt", encoding="utf-8"):
        x, y = line.rstrip("\n").split("\t")
        d[int(x)].add(int(y))
    return d


def _sentences(raw: Path, lang: str, wanted: set[int]) -> dict[int, str]:
    path = _get(f"{TATOEBA}/{lang}/{lang}_sentences.tsv.bz2", raw / f"{lang}_sentences.tsv.bz2")
    out = {}
    for line in bz2.open(path, "rt", encoding="utf-8"):
        sid, _lang, text = line.rstrip("\n").split("\t", 2)
        if int(sid) in wanted:
            out[int(sid)] = text
    return out


WIKIDATA_GAP_S = 65  # the public endpoint may allow only 1 request per minute


def _fetch_sparql(query: str) -> list[dict]:
    full = (PREFIXES + query) if SPARQL_ENDPOINT == QLEVER else query
    url = SPARQL_ENDPOINT + "?" + urllib.parse.urlencode({"query": full, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        rows = json.load(r)["results"]["bindings"]
    return [{key: v["value"] for key, v in row.items()} for row in rows]


def sparql(query: str, cache_dir: Path, tries: int = 4) -> list[dict]:
    """Run a Wikidata query, caching the answer; raise RuntimeError if every try fails."""
    import hashlib

    cache = Path(cache_dir) / f"wikidata_{hashlib.sha1(query.encode()).hexdigest()[:16]}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    last = None
    for k in range(tries):
        gap = 1 if SPARQL_ENDPOINT == QLEVER else WIKIDATA_GAP_S
        time.sleep(gap if k == 0 else gap * (k + 1))
        try:
            rows = _fetch_sparql(query)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            return rows
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  wikidata try {k + 1}/{tries} failed: {e}", file=sys.stderr)
    raise RuntimeError(f"wikidata query failed {tries} times: {last}")


def _label(var: str) -> str:
    return f'?{var} rdfs:label ?{var}L. FILTER(lang(?{var}L)="gl")'


def wikidata_facts(cache_dir: Path) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """(galician, general) facts as (kind, subject, answer)."""
    gal, gen = [], []
    for r in sparql(cache_dir=cache_dir, query=f"SELECT DISTINCT ?pL ?bL WHERE {{ ?p wdt:P31 wd:Q5; wdt:P19 ?b; wikibase:sitelinks ?l. "
                    f"FILTER(?l >= 8) ?b wdt:P131+ wd:Q3908. {_label('p')} {_label('b')} }}"):
        gal.append(("birth", r["pL"], r["bL"]))
    for r in sparql(cache_dir=cache_dir, query=f"SELECT DISTINCT ?wL ?aL WHERE {{ ?w wdt:P50 ?a; wikibase:sitelinks ?l. FILTER(?l >= 2) "
                    f"?a wdt:P19 ?b. ?b wdt:P131+ wd:Q3908. {_label('w')} {_label('a')} }} LIMIT 1000"):
        gal.append(("work", r["wL"], r["aL"]))
    for c in GENERAL_COUNTRIES:
        for r in sparql(cache_dir=cache_dir, query=f"SELECT DISTINCT ?pL ?bL WHERE {{ ?b wdt:P17 wd:{c}. ?p wdt:P19 ?b; wdt:P31 wd:Q5; "
                        f"wikibase:sitelinks ?l. FILTER(?l >= 80) {_label('p')} {_label('b')} }} LIMIT 150"):
            gen.append(("birth", r["pL"], r["bL"]))
        for r in sparql(cache_dir=cache_dir, query=f"SELECT DISTINCT ?wL ?aL WHERE {{ ?w wdt:P50 ?a; wikibase:sitelinks ?l. FILTER(?l >= 30) "
                        f"?a wdt:P27 wd:{c}. {_label('w')} {_label('a')} }} LIMIT 100"):
            gen.append(("work", r["wL"], r["aL"]))
    return gal, gen


def wikidata_sites(cache_dir: Path) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """(galician, general) sites as ("site", name, place): Galician ones by concello, others by their
    administrative place, in the same countries as the general facts."""
    types = " ".join(f"wd:{t}" for t in SITE_TYPES)
    gal = sparql(cache_dir=cache_dir, query=f"SELECT DISTINCT ?sL ?cL WHERE {{ ?s wdt:P131+ ?c; wdt:P31 ?t; "
                 f"wikibase:sitelinks ?l. ?c wdt:P31 wd:{GALICIAN_CONCELLO}. FILTER(?l >= 3) VALUES ?t {{ {types} }} "
                 f"{_label('s')} {_label('c')} }} LIMIT 5000")
    countries = " ".join(f"wd:{c}" for c in GENERAL_COUNTRIES)
    gen = sparql(cache_dir=cache_dir, query=f"SELECT DISTINCT ?sL ?cL WHERE {{ ?s wdt:P131 ?c; wdt:P17 ?k; wdt:P31 ?t; "
                 f"wikibase:sitelinks ?l. FILTER(?l >= 3) VALUES ?k {{ {countries} }} VALUES ?t {{ {types} }} "
                 f"{_label('s')} {_label('c')} }} LIMIT 5000")
    return site_facts(gal), site_facts(gen)


def fact_item(skill: str, role: str, k: int, fact: tuple[str, str, str]) -> ProbeItem:
    kind, subj, ans = fact
    prompt = {"birth": f"{subj} naceu en", "work": f"«{subj}» é unha obra de",
              "site": f"«{subj}» atópase en"}[kind]
    return ProbeItem(f"{skill}-{role[0]}{k}", skill, role, prompt, f" {ans}")


DATA_EXT = (".tsv", ".csv", ".jsonl", ".json", ".parquet", ".txt")


def eval_files(names: list[str]) -> list[str]:
    """Data files holding evaluation splits: everything not named train, or all if only train exists."""
    data = sorted(n for n in names if n.lower().endswith(DATA_EXT) and not n.lower().startswith("readme"))
    non_train = [n for n in data if "train" not in n.lower()]
    return non_train or data


def file_texts(path: Path) -> list[str]:
    """All text in a data file, one string per row (tsv/csv/txt rows, json(l)/parquet values)."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return [" ".join(str(v) for v in row.values()) for row in pq.read_table(path).to_pylist()]
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".jsonl":
        return [" ".join(str(v) for v in json.loads(l).values()) for l in text.splitlines() if l.strip()]
    if path.suffix == ".json":
        data = json.loads(text)
        rows = data if isinstance(data, list) else data.get("data", [data])
        return [json.dumps(r, ensure_ascii=False) for r in rows]
    return text.splitlines()


def bench_texts() -> tuple[list[str], dict]:
    """Text of every galician_bench evaluation split; raises if any set cannot be read."""
    from huggingface_hub import hf_hub_download, list_repo_files

    texts, checked = [], {}
    for name in BENCH:
        repo = f"proxectonos/{name}"
        files = eval_files(list_repo_files(repo, repo_type="dataset"))
        if not files:
            raise RuntimeError(f"no evaluation files found in {repo}")
        for f in files:
            texts.extend(file_texts(Path(hf_hub_download(repo, f, repo_type="dataset"))))
        checked[name] = files
    return texts, checked


def build(out: Path, n: int, seed: int = 0) -> dict:
    from datasets import load_dataset

    rng = random.Random(seed)
    raw = out / "raw"
    terms = [t.strip() for t in (Path(__file__).parent / "galicia_terms.txt").read_text().splitlines()
             if t.strip() and not t.startswith("#")]
    manifest = {"seed": seed, "n": n, "sources": {}, "counts": {}, "dropped_decontam": {}}

    print("tatoeba", file=sys.stderr)
    pairs = [("glg", "spa"), ("glg", "por"), ("glg", "eng"), ("spa", "por"), ("spa", "eng"), ("eng", "por")]
    links = {p: _links(raw, *p) for p in pairs}
    groups = four_way_groups(links)
    rng.shuffle(groups)
    groups = groups[: n * 2]  # spare for decontamination losses
    sents = {}
    for lang in LANGS:
        sents.update(_sentences(raw, lang, {g[lang] for g in groups}))
    groups = [g for g in groups if all(g[l] in sents for l in LANGS)]
    sets = language_sets(groups, sents)
    manifest["sources"]["language"] = {"source": "Tatoeba", "licence": "CC BY 2.0 FR",
                                       "groups": len(groups), "via_pivot": sum(g["pivot"] for g in groups)}

    print("wikidata", file=sys.stderr)
    gal, gen = wikidata_facts(raw)
    gen = [f for f in gen if not mentions_galicia(" ".join(f[1:]), terms)]
    gal, gen = list(dict.fromkeys(gal)), list(dict.fromkeys(gen))
    rng.shuffle(gal)
    rng.shuffle(gen)
    half = len(gen) // 2
    culture_contrast, general = gen[:half], gen[half:]
    # Culture v2: half people and works, half places (sites). Its own random stream, so no other set changes.
    srng = random.Random(seed + 1)
    gal_sites, gen_sites = wikidata_sites(raw)
    gen_sites = [f for f in gen_sites if not mentions_galicia(" ".join(f[1:]), terms)]
    srng.shuffle(gal_sites)
    srng.shuffle(gen_sites)
    m = min(len(gal), len(culture_contrast), n * 2)
    sk_facts, co_facts = culture_mix(gal[:m], gal_sites, m), culture_mix(culture_contrast[:m], gen_sites, m)
    srng.shuffle(sk_facts)
    srng.shuffle(co_facts)
    sets["gl_culture"] = ([fact_item("gl_culture", "skill", k, f) for k, f in enumerate(sk_facts)]
                          + [fact_item("gl_culture", "contrast", k, f) for k, f in enumerate(co_facts)])
    manifest["sources"]["sites"] = {"source": "Wikidata", "licence": "CC0", "endpoint": SPARQL_ENDPOINT,
                                    "galician": len(gal_sites), "general": len(gen_sites)}
    manifest["culture_version"] = 2
    gk = [fact_item("general_knowledge", "skill", k, f) for k, f in enumerate(general[: n * 2])]
    sets["general_knowledge"] = gk + shuffled_contrast(gk, seed)
    manifest["sources"]["facts"] = {"source": "Wikidata", "licence": "CC0", "galician": len(gal),
                                    "general": len(gen)}

    print("gsm8k", file=sys.stderr)
    gsm = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm)
    sk, co = [], []
    for k, row in enumerate(gsm[: n * 2]):
        ans = row["answer"].split("####")[-1].strip()
        sk.append(ProbeItem(f"reasoning-s{k}", "reasoning", "skill", row["question"] + "\nAnswer:", f" {ans}"))
        co.append(ProbeItem(f"reasoning-c{k}", "reasoning", "contrast", f"Repeat the number: {ans}\nAnswer:", f" {ans}"))
    sets["reasoning"] = sk + co
    manifest["sources"]["reasoning"] = {"source": "openai/gsm8k main/train", "licence": "MIT"}

    print("oasst2_gl", file=sys.stderr)
    rows = list(load_dataset("proxectonos/oasst2_gl", split="train"))
    first_reply = {}
    for r in rows:
        if r["role"] == "assistant" and r["parent_id"] not in first_reply:
            first_reply[r["parent_id"]] = r["text"]
    pairs_ = [(r["text"], first_reply[r["message_id"]]) for r in rows
              if r["role"] == "prompter" and not r["parent_id"] and r["message_id"] in first_reply]
    rng.shuffle(pairs_)
    sk, co = [], []
    for k, (q, a) in enumerate(pairs_[: n * 2]):
        a = a.strip()[:400]
        sk.append(ProbeItem(f"instructions-s{k}", "instructions", "skill", q.strip() + "\n\n", " " + a))
        co.append(ProbeItem(f"instructions-c{k}", "instructions", "contrast", "", " " + a))
    sets["instructions"] = sk + co
    manifest["sources"]["instructions"] = {"source": "proxectonos/oasst2_gl", "licence": "Apache-2.0"}

    print("decontamination", file=sys.stderr)
    texts, checked = bench_texts()
    grams = test_ngrams(texts)
    manifest["decontam_checked"] = checked
    final = {}
    for skill, items in sets.items():
        kept, dropped = decontaminate(items, grams)
        manifest["dropped_decontam"][skill] = len(dropped)
        sk = [i for i in kept if i.role == "skill"][:n]
        co = [i for i in kept if i.role == "contrast"][:n]
        final[skill] = sk + co
        manifest["counts"][skill] = {"skill": len(sk), "contrast": len(co)}
    write_probes(final, out, manifest)
    return manifest


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "probes" / "data"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--sparql", choices=["wdqs", "qlever"], default="wdqs",
                   help="Wikidata endpoint for queries not yet cached (qlever when WDQS rate-limits)")
    a = p.parse_args()
    global SPARQL_ENDPOINT
    SPARQL_ENDPOINT = QLEVER if a.sparql == "qlever" else WIKIDATA
    manifest = build(Path(a.out), a.n)
    short = {s: c for s, c in manifest["counts"].items() if min(c.values()) < a.n}
    print(json.dumps(manifest["counts"], indent=1))
    if short:
        print(f"SHORT of {a.n} items: {short}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
