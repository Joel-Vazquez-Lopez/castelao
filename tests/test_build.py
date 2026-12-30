import urllib.parse

from probes.build import (decontaminate, four_way_groups, language_sets, mentions_galicia,
                          shuffled_contrast, test_ngrams, write_probes)
from layermap.probes import ProbeItem, load_probes

LINKS = {  # glg 1 is complete directly; glg 2 reaches eng and por only via spa 20; glg 3 lacks por
    ("glg", "spa"): {1: {10}, 2: {20}, 3: {30}},
    ("glg", "por"): {1: {11}},
    ("glg", "eng"): {1: {12}, 3: {32}},
    ("spa", "por"): {20: {21}},
    ("spa", "eng"): {20: {22}},
    ("eng", "por"): {},
}
SENT = {1: "Ola.", 10: "Hola.", 11: "Olá.", 12: "Hello.", 2: "Grazas.", 20: "Gracias.", 21: "Obrigado.",
        22: "Thanks.", 3: "Adeus.", 30: "Adiós.", 32: "Bye."}


def test_four_way_groups():
    groups = four_way_groups(LINKS)
    assert sorted(g["glg"] for g in groups) == [1, 2]
    g2 = next(g for g in groups if g["glg"] == 2)
    assert g2 == {"glg": 2, "spa": 20, "por": 21, "eng": 22, "pivot": True}


def test_language_sets_balanced():
    sets = language_sets(four_way_groups(LINKS), SENT)
    assert set(sets) == {"gl_lang", "es_lang", "pt_lang", "en_lang"}
    gl = sets["gl_lang"]
    assert [i.target for i in gl if i.role == "skill"] == ["Ola.", "Grazas."]
    assert len([i for i in gl if i.role == "contrast"]) == 2
    assert all(i.target not in ("Ola.", "Grazas.") for i in gl if i.role == "contrast")


def test_galicia_filter():
    terms = ["Galicia", "Ourense", "galeg"]
    assert mentions_galicia("Naceu en Ourense en 1950", terms)
    assert mentions_galicia("escritor galego", terms)
    assert not mentions_galicia("Naceu en París", terms)


def test_shuffled_answers_differ():
    items = [ProbeItem(f"k{i}", "general_knowledge", "skill", f"P{i} naceu en", f" C{i}") for i in range(7)]
    con = shuffled_contrast(items, seed=0)
    assert len(con) == 7 and all(c.role == "contrast" for c in con)
    for s, c in zip(items, con):
        assert c.prompt == s.prompt and c.target != s.target


def test_decontam_drops_overlap():
    test_text = "un dous tres catro cinco seis sete oito nove dez once doce trece catorce"
    grams = test_ngrams([test_text], n=13)
    ok = ProbeItem("a", "x", "skill", "", " Unha frase curta sen nada en común.")
    bad = ProbeItem("b", "x", "skill", "Di:", " un dous tres catro cinco seis sete oito nove dez once doce trece")
    kept, dropped = decontaminate([ok, bad], grams, n=13)
    assert [i.id for i in kept] == ["a"] and dropped == ["b"]


def test_output_loads(tmp_path):
    sets = language_sets(four_way_groups(LINKS), SENT)
    write_probes(sets, tmp_path, manifest={"note": "test"})
    probes = load_probes(str(tmp_path))
    assert set(probes) == {"gl_lang", "es_lang", "pt_lang", "en_lang"}
    assert (tmp_path / "MANIFEST.json").exists()


def test_sparql_failure_is_loud(monkeypatch, tmp_path):
    import urllib.request

    import pytest

    import probes.build as b

    def boom(*a, **k):
        raise OSError("HTTP Error 429")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="wikidata"):
        b.sparql("SELECT 1", cache_dir=tmp_path, tries=2)


def test_sparql_uses_cache(monkeypatch, tmp_path):
    import probes.build as b

    calls = []
    monkeypatch.setattr(b, "_fetch_sparql", lambda q: calls.append(q) or [{"x": "1"}])
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    assert b.sparql("Q", cache_dir=tmp_path) == [{"x": "1"}]
    assert b.sparql("Q", cache_dir=tmp_path) == [{"x": "1"}]
    assert len(calls) == 1


def test_eval_files_selection():
    from probes.build import eval_files

    assert eval_files([".gitattributes", "README.md", "test.tsv", "train.tsv", "val.tsv"]) == ["test.tsv", "val.tsv"]
    assert eval_files(["README.md", "XStoryCloze_test_gl.tsv", "XStoryCloze_train_gl.tsv"]) == ["XStoryCloze_test_gl.tsv"]
    # a set published only as "train" (e.g. belebele) is all evaluation data
    assert eval_files(["README.md", "data/train-00000.parquet"]) == ["data/train-00000.parquet"]


def test_file_texts(tmp_path):
    from probes.build import file_texts

    (tmp_path / "a.tsv").write_text("id\tsentence\n1\tUnha frase de proba aquí\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text('{"text": "Outra frase", "n": 3}\n', encoding="utf-8")
    texts = file_texts(tmp_path / "a.tsv") + file_texts(tmp_path / "b.jsonl")
    assert any("Unha frase de proba" in t for t in texts) and any("Outra frase" in t for t in texts)


def test_site_facts_drop_leaks_and_ambiguous():
    from probes.build import site_facts

    rows = [{"sL": "termas romanas de Lugo", "cL": "Lugo"},          # answer is in the name
            {"sL": "dolmen de Axeitos", "cL": "Ribeira"},
            {"sL": "dolmen de Axeitos", "cL": "Ribeira"},              # duplicate row
            {"sL": "Monte Pindo", "cL": "Carnota"}, {"sL": "Monte Pindo", "cL": "Mazaricos"}]  # two places
    assert site_facts(rows) == [("site", "dolmen de Axeitos", "Ribeira")]


def test_site_item_template():
    from probes.build import fact_item

    it = fact_item("gl_culture", "skill", 0, ("site", "dolmen de Axeitos", "Ribeira"))
    assert (it.prompt, it.target) == ("«dolmen de Axeitos» atópase en", " Ribeira")


def test_culture_mix_takes_half_of_each():
    from probes.build import culture_mix

    people = [("birth", f"p{k}", "x") for k in range(10)]
    sites = [("site", f"s{k}", "y") for k in range(10)]
    out = culture_mix(people, sites, 6)
    assert len(out) == 6 and sum(f[0] == "site" for f in out) == 3
    assert culture_mix(people, sites[:1], 6).count(sites[0]) == 1 and len(culture_mix(people, sites[:1], 6)) == 6


def test_qlever_query_gets_prefixes(monkeypatch):
    import io
    import urllib.request

    import probes.build as b

    seen = []

    def fake(req, timeout=None):
        seen.append(urllib.parse.unquote_plus(req.full_url))
        return io.BytesIO(b'{"results": {"bindings": []}}')

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr(b, "SPARQL_ENDPOINT", b.QLEVER)
    b._fetch_sparql("SELECT ?x WHERE { ?x wdt:P31 wd:Q5 }")
    assert seen[0].startswith(b.QLEVER) and "PREFIX wdt:" in seen[0]
