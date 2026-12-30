import json
import subprocess
import sys

import pytest
import torch
from transformers import AutoTokenizer

from layermap.train import chat_examples, collate

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TEMPLATE = ("{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</s>{% endfor %}"
            "{% if add_generation_prompt %}<assistant>{% endif %}")


@pytest.fixture(scope="module")
def tok():
    t = AutoTokenizer.from_pretrained(TINY)
    t.chat_template = TEMPLATE
    return t


def test_only_the_final_reply_is_learned(tok):
    conv = [{"role": "user", "content": "Ola?"}, {"role": "assistant", "content": "Ola! Que tal?"},
            {"role": "user", "content": "Ben."}, {"role": "assistant", "content": "Alégrome moito."}]
    (ids, labels), = chat_examples([conv], tok, seq_len=256)
    assert len(ids) == len(labels)
    learned = [t for t, l in zip(ids, labels) if l != -100]
    assert tok.decode(learned).replace(" ", "") == "Alégromemoito.</s>"
    assert labels[: len(ids) - len(learned)] == [-100] * (len(ids) - len(learned))


def test_too_long_prompts_are_skipped_and_long_replies_cut(tok):
    long_q = [{"role": "user", "content": "palabra " * 300}, {"role": "assistant", "content": "Si."}]
    long_a = [{"role": "user", "content": "Ola?"}, {"role": "assistant", "content": "palabra " * 300}]
    out = chat_examples([long_q, long_a], tok, seq_len=64)
    assert len(out) == 1 and len(out[0][0]) == 64


def test_collate_pads_without_learning_the_padding():
    batch = collate([([5, 6, 7], [-100, 6, 7]), ([8, 9], [8, 9])], pad_id=0)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 9, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [8, 9, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_train_on_chat_data_end_to_end(tmp_path, tok):
    tdir = tmp_path / "tok"
    tok.save_pretrained(tdir)                      # the tiny model with a chat template
    from transformers import AutoModelForCausalLM

    AutoModelForCausalLM.from_pretrained(TINY).save_pretrained(tdir)
    data = tmp_path / "chat.jsonl"
    data.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Pregunta {k}?"},
                                                       {"role": "assistant", "content": f"Resposta número {k}."}]})
                              for k in range(12)))
    r = subprocess.run([sys.executable, "-m", "layermap", "train", "--model", str(tdir), "--revision", "local",
                        "--chat-data", str(data), "--out", str(tmp_path), "--name", "c", "--steps", "3",
                        "--seq-len", "32", "--batch-size", "4", "--dtype", "float32", "--device", "cpu",
                        "--targets", "1:mlp", "--lr", "0.01"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "c.json").read_text())
    assert rec["chat_data"].endswith("chat.jsonl") and len(rec["losses"]) == 3
    assert all(torch.isfinite(torch.tensor(rec["losses"])))
