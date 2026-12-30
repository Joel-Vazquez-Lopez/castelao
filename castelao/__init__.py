"""Castelao: a base model plus a Galician adapter that is on only for Galician.

    from castelao import Castelao
    bot = Castelao.from_pretrained("google/gemma-4-E4B-it", "path/or/hub-id/of/the/adapter")
    bot.generate("Cal é a capital de Galicia?")             # detected as Galician: adapter on
    bot.generate("What is the capital of Galicia?")         # anything else: the original model

In every other language the output is exactly the base model's.
"""
from __future__ import annotations

from contextlib import nullcontext

GLOTLID = ("cis-lmu/glotlid", "239893c93463dda1119e118891efe60ccf0062bf")  # Apache-2.0
CODES = {"__label__glg_Latn": "gl", "__label__spa_Latn": "es", "__label__por_Latn": "pt", "__label__eng_Latn": "en"}


def glotlid(languages=("gl", "es", "pt", "en")):
    """A detector restricted to the given languages (GlotLID; needs the fasttext package).
    Short single sentences: Spanish 100%, Portuguese 99.5%, Galician 83% (misses go to es/pt, which
    just means the original model answers); three sentences together: Galician 99%."""
    import fasttext
    from huggingface_hub import hf_hub_download

    model = fasttext.load_model(hf_hub_download(GLOTLID[0], "model.bin", revision=GLOTLID[1]))
    keep = {k: v for k, v in CODES.items() if v in languages}

    def detect(text: str) -> str:
        # the low-level call: fasttext's predict() breaks on NumPy 2
        preds = model.f.predict(" ".join(text.split()) + "\n", -1, 0.0, "strict")
        return keep[max((p for p in preds if p[1] in keep), key=lambda p: p[0])[1]]

    return detect


class Castelao:
    def __init__(self, model, tokenizer, detect=None, language: str = "gl"):
        self.model, self.tokenizer, self.language = model, tokenizer, language
        self._detect = detect

    @classmethod
    def from_pretrained(cls, base: str, adapter, revision: str | None = None, detect=None, **load_kwargs):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(base, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(base, revision=revision, **load_kwargs)
        model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        return cls(model, tok, detect)

    def detect(self, text: str) -> str:
        if self._detect is None:
            self._detect = glotlid()
        return self._detect(text)

    def adapter_for(self, text: str, lang: str = "auto") -> bool:
        return (self.detect(text) if lang == "auto" else lang) == self.language

    def _prompt(self, prompt_or_messages) -> tuple[str, str]:
        """(text to detect the language of, text to feed the model)."""
        if isinstance(prompt_or_messages, str):
            return prompt_or_messages, prompt_or_messages
        msgs = prompt_or_messages
        last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return last_user, text

    def generate(self, prompt_or_messages, lang: str = "auto", max_new_tokens: int = 256, **gen) -> str:
        import torch

        detect_on, text = self._prompt(prompt_or_messages)
        on = self.adapter_for(detect_on, lang)
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=isinstance(prompt_or_messages, str))
        ids = {k: v.to(self.model.device) for k, v in ids.items()}
        gen.setdefault("do_sample", False)
        with torch.no_grad(), (nullcontext() if on else self.model.disable_adapter()):
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, **gen)
        return self.tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
