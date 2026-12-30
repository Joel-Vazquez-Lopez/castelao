import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tests.test_export import TINY, _trained_adapter


@pytest.fixture
def bot(tmp_path):
    pytest.importorskip("peft")
    from castelao import Castelao
    from layermap.export import to_peft

    _trained_adapter(tmp_path)
    to_peft(tmp_path / "a.lora.pt", tmp_path / "peft")
    return Castelao.from_pretrained(TINY, tmp_path / "peft", detect=lambda text: "gl" if text.startswith("ola") else "es")


def _greedy(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=5, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def test_galician_uses_the_adapter_and_other_languages_the_original(bot):
    tok = AutoTokenizer.from_pretrained(TINY)
    base = AutoModelForCausalLM.from_pretrained(TINY)
    want_base = _greedy(base, tok, "hola amigo")
    with_ad = bot.generate("hola amigo", lang="gl", max_new_tokens=5)
    without = bot.generate("hola amigo", lang="es", max_new_tokens=5)
    assert without == want_base
    assert with_ad != without


def test_auto_follows_the_detector(bot):
    assert bot.adapter_for("ola, que tal?") is True
    assert bot.adapter_for("hola, ¿qué tal?") is False
    assert bot.generate("ola amigo", max_new_tokens=5) == bot.generate("ola amigo", lang="gl", max_new_tokens=5)
    assert bot.generate("hola amigo", max_new_tokens=5) == bot.generate("hola amigo", lang="es", max_new_tokens=5)


def test_real_detector_tells_galician_from_spanish_and_portuguese():
    pytest.importorskip("fasttext")
    from castelao import glotlid

    detect = glotlid()
    assert detect("Onte fomos á praia con meus pais e despois xantamos nunha taberna do porto.") == "gl"
    assert detect("Ayer fuimos a la playa con mis padres y después comimos en una taberna del puerto.") == "es"
    assert detect("Ontem fomos à praia com os meus pais e depois almoçámos numa taberna do porto.") == "pt"
