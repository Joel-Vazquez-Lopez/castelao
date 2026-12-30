"""Does the model answer Galician questions in Galician? Generate answers, then let a language
detector (castelao.glotlid) say which language each answer is in."""
from __future__ import annotations

from collections import Counter

import torch


def generate_all(model, tok, prompts: list[str], chat: bool, max_new_tokens: int, batch_size: int,
                 system: str | None = None) -> list[str]:
    """Greedy answers, in batches with left padding (so every prompt ends where generation starts)."""
    side, pad = tok.padding_side, tok.pad_token
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = model.get_input_embeddings().weight.device
    out: list[str] = []
    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            if chat:
                head = [{"role": "system", "content": system}] if system else []
                texts = [tok.apply_chat_template(head + [{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True) for p in batch]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            else:
                enc = tok(batch, return_tensors="pt", padding=True)
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            out += [tok.decode(row, skip_special_tokens=True).strip() for row in new]
    finally:
        tok.padding_side = side
        tok.pad_token = pad
    return out


def summarize(answers: list[str], detect) -> dict:
    """Share of each detected language among the non-empty answers."""
    langs = [detect(a) for a in answers if a.strip()]
    counts = Counter(langs)
    n = len(langs) or 1
    return {"n": len(answers), "empty": len(answers) - len(langs),
            "share": {k: v / n for k, v in counts.most_common()}, "galician": counts.get("gl", 0) / n}


def answer_nll(model, tok, prompts: list[str], answers: list[str], chat: bool, batch_size: int = 8,
               system: str | None = None) -> list[float]:
    """Mean negative log-likelihood per answer token under the model as it is now (a fluency check:
    run it with steering and adapters off). Empty answers give nan."""
    dev = model.get_input_embeddings().weight.device
    out: list[float] = []
    for i in range(0, len(prompts), batch_size):
        rows = []
        for p, ans in zip(prompts[i : i + batch_size], answers[i : i + batch_size]):
            if chat:
                head = [{"role": "system", "content": system}] if system else []
                text = tok.apply_chat_template(head + [{"role": "user", "content": p}], tokenize=False,
                                               add_generation_prompt=True)
                p_ids = tok(text, add_special_tokens=False).input_ids
            else:
                p_ids = tok(p).input_ids
            a_ids = tok(ans, add_special_tokens=False).input_ids
            rows.append((p_ids, a_ids))
        n = max(len(p) + len(a) for p, a in rows)
        pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        ids = torch.full((len(rows), n), pad)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for r, (p, a) in enumerate(rows):
            ids[r, : len(p) + len(a)] = torch.tensor(p + a)
            mask[r, : len(p) + len(a)] = 1
        with torch.no_grad():
            logp = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).logits.float().log_softmax(-1).cpu()
        for r, (p, a) in enumerate(rows):
            if not a:
                out.append(float("nan"))
                continue
            lp = logp[r, len(p) - 1 : len(p) + len(a) - 1]
            out.append(float(-lp.gather(1, torch.tensor(a).unsqueeze(1)).mean()))
    return out
