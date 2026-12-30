"""Score probe targets: negative log-likelihood of the target only, in bits per character."""
from __future__ import annotations

import math

import numpy as np
import torch

from layermap.probes import ProbeItem


def encode(tokenizer, item: ProbeItem, max_length: int | None = None) -> tuple[list[int], int]:
    """Token ids of prompt + target and the number of prompt tokens.

    Prompt and target are tokenized separately so the boundary is exact. The prompt gets the
    tokenizer's special tokens (e.g. BOS); if the sequence is too long the prompt is cut from the
    left (keeping a leading BOS), never the target.
    """
    prompt = tokenizer(item.prompt, add_special_tokens=True)["input_ids"]
    target = tokenizer(item.target, add_special_tokens=False)["input_ids"]
    if not prompt:  # tokenizer adds no start token (e.g. Qwen): start from its BOS or end-of-text token
        start = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        if start is None:
            raise ValueError(f"item {item.id}: empty prompt and the tokenizer has no BOS or EOS token")
        prompt = [start]
    if max_length is not None and len(prompt) + len(target) > max_length:
        room = max_length - len(target)
        bos = prompt[:1] if prompt[0] == tokenizer.bos_token_id else []
        if room < len(bos) + (0 if bos else 1):
            raise ValueError(f"item {item.id}: target alone exceeds max_length={max_length}")
        keep = room - len(bos)
        prompt = bos + (prompt[len(prompt) - keep:] if keep > 0 else [])
    return prompt + target, len(prompt)


def _pad_id(tokenizer) -> int:
    for t in (tokenizer.pad_token_id, tokenizer.eos_token_id):
        if t is not None:
            return t
    return 0


def batch_target_nats(model, tokenizer, items: list[ProbeItem], max_length: int | None = None) -> torch.Tensor:
    """Summed target NLL (nats) per item for one batch, as a tensor (keeps the graph if grads are on)."""
    enc = [encode(tokenizer, it, max_length) for it in items]
    width = max(len(ids) for ids, _ in enc)
    device = model.get_input_embeddings().weight.device  # where inputs go, also when split over GPUs
    input_ids = torch.full((len(enc), width), _pad_id(tokenizer), dtype=torch.long)
    attn = torch.zeros((len(enc), width), dtype=torch.long)
    score_mask = torch.zeros((len(enc), width - 1), dtype=torch.bool)
    for r, (ids, n_prompt) in enumerate(enc):
        input_ids[r, : len(ids)] = torch.tensor(ids)
        attn[r, : len(ids)] = 1
        score_mask[r, n_prompt - 1 : len(ids) - 1] = True  # predictions of target tokens
    input_ids, attn, score_mask = input_ids.to(device), attn.to(device), score_mask.to(device)
    logits = model(input_ids=input_ids, attention_mask=attn).logits[:, :-1].float()
    input_ids, score_mask = input_ids.to(logits.device), score_mask.to(logits.device)
    logp = torch.log_softmax(logits, dim=-1)
    tok_nll = -logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (tok_nll * score_mask).sum(dim=1)


def bits_per_char(model, tokenizer, items: list[ProbeItem], batch_size: int = 8,
                  max_length: int | None = None) -> np.ndarray:
    """Bits per character of each item's target, given its prompt."""
    out = []
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            nats = batch_target_nats(model, tokenizer, batch, max_length).cpu().numpy()
            out.extend(n / math.log(2) / len(it.target) for n, it in zip(nats, batch))
    return np.asarray(out, dtype=np.float64)
