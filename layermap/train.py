"""Train only chosen parts of a model, with small LoRA adapters on their linear layers; all else frozen."""
from __future__ import annotations

import math
import random

import torch
from torch import nn

from layermap.parts import Part


class LoRALinear(nn.Module):
    """base(x) + scale * B(A(x)). A and B are float32; B starts at zero, so at first nothing changes."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator | None = None):
        super().__init__()
        self.base = base
        for q in base.parameters():
            q.requires_grad_(False)
        dev = base.weight.device
        bound = 1 / math.sqrt(base.in_features)  # as nn.Linear's default initialisation
        a = (torch.rand(rank, base.in_features, generator=generator) * 2 - 1) * bound
        self.A = nn.Parameter(a.to(device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(x.dtype)


def _parent(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    path, _, leaf = name.rpartition(".")
    return (model.get_submodule(path) if path else model), leaf


def add_lora(model: nn.Module, parts: list[Part], rank: int = 16, alpha: float = 32,
             init_seed: int = 0) -> list[nn.Parameter]:
    """Freeze the model and put an adapter on every linear layer inside the chosen parts.
    The adapters' starting weights come from init_seed, so runs are repeatable."""
    gen = torch.Generator().manual_seed(init_seed)
    if getattr(model, "_lora_flags", None) is not None:
        raise ValueError("model already has adapters; call remove_lora first")
    model._lora_flags = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    params, ids = [], {id(part.module) for part in parts}
    for name, module in list(model.named_modules()):
        if id(module) not in ids:
            continue
        for sub, lin in list(module.named_modules()):
            if isinstance(lin, nn.Linear) and sub:
                parent, leaf = _parent(module, sub)
                wrapped = LoRALinear(lin, rank, alpha, gen)
                setattr(parent, leaf, wrapped)
                params += [wrapped.A, wrapped.B]
    if not params:
        raise ValueError("the chosen parts have no linear layers")
    return params


def remove_lora(model: nn.Module) -> None:
    """Put the original linear layers back and restore every requires_grad flag."""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parent, leaf = _parent(model, name)
            setattr(parent, leaf, module.base)
    flags = getattr(model, "_lora_flags", None) or {}
    for n, p in model.named_parameters():
        p.requires_grad_(flags.get(n, p.requires_grad))
    model._lora_flags = None


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {f"{n}.{k}": getattr(m, k).detach().cpu() for n, m in model.named_modules()
            if isinstance(m, LoRALinear) for k in ("A", "B")}


def load_lora(model: nn.Module, path, strength: float = 1.0) -> dict:
    """Put a saved adapter (NAME.lora.pt, with its training record NAME.json beside it) back on the
    model, frozen. strength multiplies the adapter's change (0 = plain model, 1 = as trained).
    Returns the training record, with strength added."""
    import json
    from pathlib import Path

    from layermap.parts import find_parts

    path = Path(path)
    meta = json.loads(path.with_name(path.name.removesuffix(".lora.pt") + ".json").read_text(encoding="utf-8"))
    add_lora(model, pick_parts(find_parts(model), ",".join(meta["parts"])), meta["rank"], meta["alpha"])
    state = torch.load(path, map_location="cpu")
    mods = dict(model.named_modules())
    have = {f"{n}.{k}" for n, m in mods.items() if isinstance(m, LoRALinear) for k in ("A", "B")}
    if have != set(state):
        raise ValueError(f"adapter does not match the model: {sorted(have ^ set(state))[:3]}")
    with torch.no_grad():
        for key, val in state.items():
            name, attr = key.rsplit(".", 1)
            getattr(mods[name], attr).copy_(val)
    for m in mods.values():
        if isinstance(m, LoRALinear):
            m.scale *= strength
    meta["strength"] = strength
    for p in model.parameters():
        p.requires_grad_(False)
    return meta


def pick_parts(parts: list[Part], spec: str) -> list[Part]:
    """'41:mlp,12:mlp' -> those parts, in that order."""
    index = {(p.layer, p.kind): p for p in parts}
    out = []
    for item in spec.split(","):
        layer, kind = item.strip().split(":")
        key = (int(layer), kind)
        if key not in index:
            raise ValueError(f"no part {item!r}")
        out.append(index[key])
    return out


def random_parts(parts: list[Part], k: int, kind: str, seed: int, exclude: list[Part] = ()) -> list[Part]:
    """k random parts of one kind, never one of `exclude`; the same seed gives the same draw."""
    pool = [p for p in parts if p.kind == kind and all(p is not e for e in exclude)]
    if k > len(pool):
        raise ValueError(f"only {len(pool)} {kind} parts to draw from")
    return random.Random(seed).sample(pool, k)


def text_chunks(texts: list[str], tokenizer, seq_len: int) -> list[list[int]]:
    """Tokenize, join with EOS and cut into full chunks of seq_len tokens (the rest is dropped)."""
    eos = tokenizer.eos_token_id
    ids: list[int] = []
    for t in texts:
        ids += tokenizer(t, add_special_tokens=False)["input_ids"] + ([eos] if eos is not None else [])
    return [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]


def enable_checkpointing(model) -> None:
    """Keep only each layer's input during training and recompute the rest on the way back."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None:
            cfg.use_cache = False


def even_device_map(model: nn.Module, n_devices: int) -> dict[str, int]:
    """Split a model's blocks, in order, so each device gets about the same bytes of weights.
    accelerate's own split keeps room for the largest block on every device, so with Gemma 4's 5 GiB
    per-layer embedding table it cannot balance two 15 GiB GPUs. A tied weight stays with its owner."""
    no_split = set(getattr(model, "_no_split_modules", None) or [])
    blocks: list[tuple[str, list[nn.Parameter]]] = []

    def walk(mod: nn.Module, prefix: str) -> None:
        kids = list(mod.named_children())
        if type(mod).__name__ in no_split or not kids:
            blocks.append((prefix, list(mod.parameters())))
            return
        for pname, prm in mod.named_parameters(recurse=False):
            blocks.append((f"{prefix}.{pname}" if prefix else pname, [prm]))
        for cname, child in kids:
            walk(child, f"{prefix}.{cname}" if prefix else cname)

    walk(model, "")
    owner: dict[int, int] = {}
    sized = []
    for name, ps in blocks:
        new = [p for p in ps if id(p) not in owner]
        for p in new:
            owner[id(p)] = len(sized)
        sized.append((name, ps, sum(p.numel() * p.element_size() for p in new)))
    total = sum(sz for _, _, sz in sized) or 1
    out, devs, cum = {}, [], 0
    for i, (name, ps, sz) in enumerate(sized):
        if sz == 0 and ps:  # only tied weights: go where they live
            d = devs[owner[id(ps[0])]]
        else:
            d = min(n_devices - 1, int((cum + sz / 2) / (total / n_devices)))
        devs.append(d)
        cum += sz
        out[name] = d
    return out


def offloaded(device_map: dict | None) -> list[str]:
    """Modules a device map puts on the CPU or disk (training there would crawl)."""
    return [k for k, v in (device_map or {}).items() if v in ("cpu", "disk")]


def chat_examples(convs: list[list[dict]], tok, seq_len: int) -> list[tuple[list[int], list[int]]]:
    """(input ids, labels) per conversation, through the tokenizer's chat template. Only the final reply
    (with its end-of-turn marker) is learned; the rest is labelled -100. A reply longer than seq_len is
    cut; a conversation whose prompt alone nearly fills seq_len is skipped."""
    out = []
    for msgs in convs:
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)
        if not full.startswith(prompt):
            continue
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        f_ids = tok(full, add_special_tokens=False).input_ids
        if f_ids[: len(p_ids)] != p_ids:  # tokenization shifted at the boundary: join the two halves
            f_ids = p_ids + tok(full[len(prompt):], add_special_tokens=False).input_ids
        if len(p_ids) > seq_len - 16:
            continue
        f_ids = f_ids[:seq_len]
        out.append((f_ids, [-100] * len(p_ids) + f_ids[len(p_ids):]))
    return out


def collate(examples: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch; padding is masked out and never learned."""
    n = max(len(ids) for ids, _ in examples)
    ids = [x + [pad_id] * (n - len(x)) for x, _ in examples]
    labels = [y + [-100] * (n - len(y)) for _, y in examples]
    mask = [[1] * len(x) + [0] * (n - len(x)) for x, _ in examples]
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


def train_steps(model, params, chunks, steps: int, lr: float, batch_size: int, seed: int = 0,
                log=None, log_every: int = 10, checkpointing: bool = False, pad_id: int = 0) -> list[float]:
    """AdamW on the adapters; mean next-token loss on the chunks. Returns the loss of every step.
    With checkpointing the model runs in training mode (transformers only checkpoints then), so the
    caller must make sure it has no dropout. Chunks are token lists (plain text: every token learned) or
    (ids, labels) pairs (chat: see chat_examples), padded per batch with pad_id."""
    if not chunks:
        raise ValueError("no training chunks")
    rng = random.Random(seed)
    order: list[int] = []
    dev = model.get_input_embeddings().weight.device
    fp16 = dev.type == "cuda" and model.get_input_embeddings().weight.dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if fp16 else None
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    was_training = model.training
    model.train(checkpointing)  # eval mode otherwise: no dropout; gradients still flow
    losses = []
    try:
        for step in range(steps):
            if len(order) < batch_size:
                more = list(range(len(chunks)))
                rng.shuffle(more)
                order += more
            picked = [chunks[order.pop()] for _ in range(batch_size)]
            if isinstance(picked[0], tuple):
                b = {k: v.to(dev) for k, v in collate(picked, pad_id).items()}
                loss = model(**b, use_cache=False).loss
            else:
                batch = torch.tensor(picked, device=dev)
                loss = model(input_ids=batch, labels=batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is not finite at step {step + 1} (16-bit overflow?)")
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            losses.append(float(loss))
            if log and (step + 1) % log_every == 0:
                log(f"step {step + 1}/{steps} loss {sum(losses[-log_every:]) / log_every:.4f}")
    finally:
        opt.zero_grad(set_to_none=True)
        model.train(was_training)
    return losses


def parse_max_memory(spec: str | None) -> dict | None:
    """'0=9GiB,1=14GiB,cpu=30GiB' -> {0: '9GiB', 1: '14GiB', 'cpu': '30GiB'} for from_pretrained."""
    if not spec:
        return None
    out = {}
    for item in spec.split(","):
        k, v = item.split("=")
        out[int(k) if k.strip().isdigit() else k.strip()] = v.strip()
    return out
