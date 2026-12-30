import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from layermap.drift import generate_all, summarize

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def tiny():
    tok = AutoTokenizer.from_pretrained(TINY)
    model = AutoModelForCausalLM.from_pretrained(TINY).eval()
    return model, tok


def test_batched_answers_match_one_at_a_time(tiny):
    model, tok = tiny
    prompts = ["Ola, que tal?", "Cal é a capital de Galicia e por que?", "Si"]
    side, pad = tok.padding_side, tok.pad_token
    together = generate_all(model, tok, prompts, chat=False, max_new_tokens=6, batch_size=3)
    alone = [generate_all(model, tok, [p], chat=False, max_new_tokens=6, batch_size=1)[0] for p in prompts]
    assert together == alone
    assert (tok.padding_side, tok.pad_token) == (side, pad)   # the caller's tokenizer settings are put back
    assert len(together) == 3 and all(isinstance(t, str) for t in together)


def test_summary_counts_languages_and_empty_answers():
    fake = {"a": "gl", "b": "es", "c": "gl"}.get
    s = summarize(["a", "b", "c", "  "], detect=fake)
    assert s["n"] == 4 and s["empty"] == 1
    assert s["share"] == {"gl": 2 / 3, "es": 1 / 3}
    assert s["galician"] == 2 / 3


def test_system_prompt_goes_first_in_the_chat(tiny):
    model, tok = tiny
    seen = []
    tok.chat_template = ("{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}"
                         "{% if add_generation_prompt %}<assistant>{% endif %}")
    real = tok.apply_chat_template
    tok.apply_chat_template = lambda msgs, **k: seen.append(msgs) or real(msgs, **k)
    try:
        generate_all(model, tok, ["Ola?"], chat=True, max_new_tokens=2, batch_size=1, system="Responde en galego.")
    finally:
        del tok.apply_chat_template
        tok.chat_template = None
    assert seen[0] == [{"role": "system", "content": "Responde en galego."}, {"role": "user", "content": "Ola?"}]


def test_answer_nll_matches_a_hand_computation(tiny):
    import torch

    from layermap.drift import answer_nll

    model, tok = tiny
    prompts, answers = ["Ola", "Cal é"], [" que tal", " a capital"]
    got = answer_nll(model, tok, prompts, answers, chat=False, batch_size=2)
    p = tok("Ola", return_tensors="pt").input_ids
    a = tok(" que tal", add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([p, a], 1)
    with torch.no_grad():
        logp = model(input_ids=ids).logits.log_softmax(-1)[0, p.shape[1] - 1 : -1]
    want = -logp.gather(1, a[0].unsqueeze(1)).mean().item()
    assert abs(got[0] - want) < 1e-4
    assert len(got) == 2 and all(x == x for x in got)
