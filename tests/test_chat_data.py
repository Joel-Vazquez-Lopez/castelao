import pytest

from scripts.chat_data import clean_conversations, oasst_conversations


def _msg(mid, parent, role, text):
    return {"message_id": mid, "parent_id": parent, "role": role, "text": text, "message_tree_id": "t"}


def test_every_assistant_reply_becomes_a_conversation_with_its_history():
    rows = [_msg("1", "", "prompter", "Ola?"), _msg("2", "1", "assistant", "Ola! Que tal?"),
            _msg("3", "2", "prompter", "Ben, e ti?"), _msg("4", "3", "assistant", "Moi ben."),
            _msg("5", "1", "assistant", "Bos días.")]
    convs = oasst_conversations(rows)
    assert [[m["content"] for m in c] for c in convs] == [
        ["Ola?", "Ola! Que tal?"], ["Ola?", "Ola! Que tal?", "Ben, e ti?", "Moi ben."], ["Ola?", "Bos días."]]
    assert all(c[0]["role"] == "user" and c[-1]["role"] == "assistant" for c in convs)


def test_conversations_touching_the_tests_are_dropped():
    bench = "un dous tres catro cinco seis sete oito nove dez once doce trece catorce"
    convs = [[{"role": "user", "content": "Cal é a capital de Galicia?"}, {"role": "assistant", "content": "Santiago."}],
             [{"role": "user", "content": "Repite: " + bench}, {"role": "assistant", "content": "Vale."}],
             [{"role": "user", "content": "Por que o ceo é azul?"}, {"role": "assistant", "content": "Pola luz."}]]
    from probes.build import test_ngrams

    kept, dropped = clean_conversations(convs, test_ngrams([bench]), {"Por que o ceo é azul?"})
    assert [c[0]["content"] for c in kept] == ["Cal é a capital de Galicia?"]
    assert dropped == {"benchmark": 1, "prompt": 1}


def test_canary_stops_everything():
    from scripts.train_text import CANARY_ID

    convs = [[{"role": "user", "content": "x " + CANARY_ID}, {"role": "assistant", "content": "y"}]]
    with pytest.raises(ValueError, match="canary"):
        clean_conversations(convs, set(), set())


def test_new_sources_become_single_turn_conversations():
    from scripts.chat_data import bens_qa_conversations, dolly_conversations, egu_conversations

    egu = egu_conversations([{"text": "Que sabes sobre Abadín?\nConcello da Terra Chá.\nTen parroquias."},
                             {"text": "sen resposta"}])
    assert egu == [[{"role": "user", "content": "Que sabes sobre Abadín?"},
                    {"role": "assistant", "content": "Concello da Terra Chá.\nTen parroquias."}]]
    dolly = dolly_conversations([{"instruction": " Dime tres ríos. ", "response": "Miño, Sil e Ulla."},
                                 {"instruction": "Baleiro", "response": " "}])
    assert dolly == [[{"role": "user", "content": "Dime tres ríos."}, {"role": "assistant", "content": "Miño, Sil e Ulla."}]]
    qa = bens_qa_conversations([{"question": "Que altura teñen?", "answer": "Entre 30 e 60 cm."}])
    assert qa[0][1]["content"] == "Entre 30 e 60 cm."
