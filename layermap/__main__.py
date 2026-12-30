"""Command line: `python -m layermap run ...` builds a map; `python -m layermap targets ...` reads one."""
from __future__ import annotations

import argparse
import sys
import time

from layermap.probes import ProbeSet, load_probes


def _limit(probes: ProbeSet, n: int | None) -> ProbeSet:
    if not n:
        return probes
    out = {}
    for s, items in probes.items():
        sk = [i for i in items if i.role == "skill"][:n]
        co = [i for i in items if i.role == "contrast"][:n]
        out[s] = sk + co
    return out


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _resolve(a) -> str | None:
    from pathlib import Path

    from huggingface_hub import model_info

    if Path(a.model).is_dir():  # a local model folder: nothing to resolve
        return "local"
    try:
        return model_info(a.model, revision=a.revision).sha
    except Exception as e:  # noqa: BLE001
        print(f"error: cannot resolve revision {a.revision!r} of {a.model}: {e}", file=sys.stderr)
        return None


def _load(a, sha: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from layermap.train import parse_max_memory

    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, a.dtype)
    where = f"device map {a.device_map}" if a.device_map else device
    log(f"loading {a.model}@{sha[:12]} on {where} ({a.dtype})")
    tok = AutoTokenizer.from_pretrained(a.model, revision=sha)
    if getattr(a, "tokenizer", None):  # e.g. a base model chatting with its instruct sibling's template
        t_repo, _, t_rev = a.tokenizer.partition("@")
        tok = AutoTokenizer.from_pretrained(t_repo, revision=t_rev or None)
    if a.device_map == "even":  # our own balanced split over every GPU (see train.even_device_map)
        from transformers import AutoConfig

        from layermap.train import even_device_map

        if not torch.cuda.is_available():
            raise SystemExit("error: --device-map even needs GPUs")
        with torch.device("meta"):
            skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(a.model, revision=sha), dtype=dtype)
        skeleton.tie_weights()
        plan = even_device_map(skeleton, torch.cuda.device_count())
        del skeleton
        model = AutoModelForCausalLM.from_pretrained(a.model, revision=sha, dtype=dtype, device_map=plan)
    elif a.device_map:
        model = AutoModelForCausalLM.from_pretrained(a.model, revision=sha, dtype=dtype, device_map=a.device_map,
                                                     max_memory=parse_max_memory(a.max_memory))
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, revision=sha, dtype=dtype).to(device)
    model.eval()
    if getattr(a, "tokenizer", None):
        from transformers import GenerationConfig

        try:
            model.generation_config = GenerationConfig.from_pretrained(t_repo, revision=t_rev or None)
        except OSError:
            pass
        log(f"tokenizer and generation settings from {a.tokenizer}")
    dm = getattr(model, "hf_device_map", None)
    if dm:
        import collections

        log("device map: " + ", ".join(f"{d}: {n} modules" for d, n in collections.Counter(map(str, dm.values())).items())
            + "; per-layer embeddings on " + str(next((v for k, v in dm.items() if "per_layer" in k), "-")))
    from layermap.train import offloaded

    off = offloaded(dm)
    if off and torch.cuda.is_available() and not a.allow_offload:
        raise SystemExit(f"error: {len(off)} modules would run from CPU or disk ({off[0]}, ...); "
                         "raise --max-memory or pass --allow-offload")
    if getattr(a, "blend", None):
        from layermap.blend import blend_from, parse_blend

        repo, rev, alpha = parse_blend(a.blend)
        n = blend_from(model, repo, rev, alpha, dtype)
        log(f"blended {n} weights: {1 - alpha:g} x {a.model} + {alpha:g} x {repo}@{rev or 'local'}")
    if torch.cuda.is_available():
        log("GPU memory: " + ", ".join(f"{i}: {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB"
                                       for i in range(torch.cuda.device_count())))
    return tok, model


def cmd_run(a) -> int:
    from layermap.map import build_map
    from layermap.measure import ablation_deltas, gradient_scores
    from layermap.parts import find_parts
    from layermap.report import save_map

    sha = _resolve(a)
    if sha is None:
        return 2
    probes = _limit(load_probes(a.probes), a.limit)
    tok, model = _load(a, sha)
    if a.heads:
        from layermap.parts import head_parts

        parts = head_parts(model, [int(x) for x in a.heads.split(",")])
        if not a.no_gradient:
            log("heads: gradient pass skipped (it measures whole parts only)")
            a.no_gradient = True
    else:
        parts = find_parts(model)
    log(f"{len(parts)} parts; skills: {', '.join(f'{s}={len(v)}' for s, v in probes.items())}")
    deltas = ablation_deltas(model, tok, probes, parts, a.batch_size, a.max_length,
                             progress=lambda j, n: log(f"ablation {j}/{n}") if j % 10 == 0 or j == n else None)
    def save(grads):
        for kind, path in save_map(build_map(a.model, sha, parts, deltas, grads, n_boot=a.n_boot), a.out).items():
            log(f"wrote {kind}: {path}")

    save(None)  # keep the ablation scores even if the gradient pass fails
    if not a.no_gradient:
        log("gradients")
        save(gradient_scores(model, tok, probes, parts, max(1, a.batch_size // 2), a.max_length))
        log("done")
    return 0


def _eval(model, tok, probes: ProbeSet, a) -> dict:
    from layermap.score import bits_per_char

    out = {}
    for s, items in probes.items():
        row = {}
        for role in ("skill", "contrast"):
            its = [i for i in items if i.role == role]
            if not its:
                continue
            row[role] = float(bits_per_char(model, tok, its, a.batch_size, a.max_length).mean())
        out[s] = row
    return out


def _read_texts(path: str) -> list[str]:
    import json
    from pathlib import Path

    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(line)["text"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [t for t in p.read_text(encoding="utf-8").split("\n\n") if t.strip()]


def cmd_train(a) -> int:
    import json
    from pathlib import Path

    import torch

    from layermap.parts import find_parts
    from layermap.train import add_lora, lora_state, pick_parts, random_parts, remove_lora, text_chunks, train_steps

    sha = _resolve(a)
    if sha is None:
        return 2
    from layermap.probes import ProbeItem

    probes = _limit(load_probes(a.eval_probes), a.eval_limit) if a.eval_probes else {}
    if a.eval_texts:  # plain held-out Galician text, scored like a skill with no contrast
        held = _read_texts(a.eval_texts)[: a.eval_text_limit]
        probes["gl_heldout_text"] = [ProbeItem(f"gl_heldout_text-s{k}", "gl_heldout_text", "skill", "", t)
                                     for k, t in enumerate(held)]
    texts = _read_texts(a.texts) if a.texts else None
    convs = ([json.loads(line)["messages"] for line in Path(a.chat_data).read_text(encoding="utf-8").splitlines()
              if line.strip()] if a.chat_data else None)
    tok, model = _load(a, sha)
    parts = find_parts(model)
    if a.targets:
        chosen = pick_parts(parts, a.targets)
    elif a.random:
        chosen = random_parts(parts, a.random, a.kind, a.seed, pick_parts(parts, a.exclude) if a.exclude else [])
    else:
        chosen = [p for p in parts if p.kind == a.kind]
    names = [f"{p.layer}:{p.kind}" for p in chosen]
    log(f"training {len(chosen)} parts: {', '.join(names)}")
    if convs is not None:
        from layermap.train import chat_examples

        chunks = chat_examples(convs, tok, a.seq_len)
        n_learn = sum(sum(l != -100 for l in y) for _, y in chunks)
        log(f"{len(convs)} conversations -> {len(chunks)} examples ({n_learn:,} reply tokens learned); "
            f"{a.steps} steps x {a.batch_size}")
    else:
        chunks = text_chunks(texts, tok, a.seq_len)
        log(f"{len(texts)} texts -> {len(chunks)} chunks of {a.seq_len} tokens; {a.steps} steps x {a.batch_size}")
    before = _eval(model, tok, probes, a) if probes else {}
    params = add_lora(model, chosen, a.rank, a.alpha)
    if a.grad_checkpoint:
        from layermap.train import enable_checkpointing

        enable_checkpointing(model)
    log(f"{sum(p.numel() for p in params):,} trainable adapter weights")
    t0 = time.time()
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    losses = train_steps(model, params, chunks, a.steps, a.lr, a.batch_size, a.data_seed, log=log,
                         checkpointing=a.grad_checkpoint, pad_id=pad)
    secs = time.time() - t0
    if torch.cuda.is_available():
        log("peak GPU memory in training: " + ", ".join(
            f"{i}: {torch.cuda.max_memory_allocated(i) / 2**30:.1f} GiB" for i in range(torch.cuda.device_count())))
    after = _eval(model, tok, probes, a) if probes else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state(model), out / f"{a.name}.lora.pt")
    remove_lora(model)
    rec = {"name": a.name, "model_id": a.model, "revision": sha, "parts": names, "rank": a.rank, "alpha": a.alpha,
           "steps": a.steps, "batch_size": a.batch_size, "seq_len": a.seq_len, "lr": a.lr, "seed": a.seed, "data_seed": a.data_seed, "grad_checkpoint": a.grad_checkpoint,
           "texts": a.texts, "chat_data": a.chat_data, "tokenizer": getattr(a, "tokenizer", None), "n_texts": len(texts if texts is not None else convs),
           "n_chunks": len(chunks), "train_seconds": round(secs, 1),
           "losses": losses, "eval_before": before, "eval_after": after}
    (out / f"{a.name}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for s in after:
        d = {r: after[s][r] - before[s][r] for r in after[s]}
        log(f"{s}: " + ", ".join(f"{r} {v:+.4f}" for r, v in d.items()) + " bits/char")
    log(f"wrote {out / a.name}.json ({secs / 60:.1f} min of training)")
    return 0


def cmd_grow(a) -> int:
    """Rank the parts an adapter does not train yet by how strongly the chat data pulls on them: the mean
    gradient norm of each part's weights on reply-only chat loss, with the adapter switched on. The next
    part to add is the one with the largest gradient per weight (parts can differ in size)."""
    import json
    import math
    import random
    from pathlib import Path

    import torch

    from layermap.parts import find_parts
    from layermap.train import chat_examples, collate, load_lora

    sha = _resolve(a)
    if sha is None:
        return 2
    convs = [json.loads(line)["messages"] for line in Path(a.chat_data).read_text(encoding="utf-8").splitlines()
             if line.strip()]
    tok, model = _load(a, sha)
    trained = []
    if a.adapter:
        meta = load_lora(model, a.adapter)
        trained = list(meta["parts"])
        log(f"adapter {a.adapter}: {', '.join(trained)}")
    parts = [p for p in find_parts(model) if p.kind == a.kind and f"{p.layer}:{p.kind}" not in trained]
    random.Random(a.seed).shuffle(convs)
    examples = chat_examples(convs, tok, a.seq_len)[: a.examples]
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    owner = {}
    for j, part in enumerate(parts):
        for name, w in part.module.named_parameters():
            if "lora" not in name.lower():
                owner[w] = j
    for w in model.parameters():
        w.requires_grad_(w in owner)
    numel = [0] * len(parts)
    for w, j in owner.items():
        numel[j] += w.numel()
    sq = [0.0] * len(parts)
    total = [0.0] * len(parts)

    def take(w):
        sq[owner[w]] += float(w.grad.float().pow(2).sum())
        w.grad = None

    hooks = [w.register_post_accumulate_grad_hook(take) for w in owner]
    first = next(model.parameters()).device
    t0 = time.time()
    try:
        for i in range(0, len(examples), a.batch_size):
            batch = {k: v.to(first) for k, v in collate(examples[i : i + a.batch_size], pad).items()}
            sq[:] = [0.0] * len(parts)
            model(**batch).loss.backward()
            for j in range(len(parts)):
                total[j] += math.sqrt(sq[j])
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
    n_batches = math.ceil(len(examples) / a.batch_size)
    ranking = sorted(({"part": f"{p.layer}:{p.kind}", "norm": total[j] / n_batches, "numel": numel[j],
                       "per_weight": total[j] / n_batches / math.sqrt(numel[j])} for j, p in enumerate(parts)),
                     key=lambda x: -x["per_weight"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"name": a.name, "model_id": a.model, "revision": sha, "adapter": a.adapter, "trained": trained,
           "chat_data": a.chat_data, "examples": len(examples), "seq_len": a.seq_len, "seed": a.seed,
           "seconds": round(time.time() - t0, 1), "ranking": ranking}
    (out / f"{a.name}.grow.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for x in ranking[:10]:
        log(f"{x['part']}: {x['per_weight']:.3e} per weight (norm {x['norm']:.3e})")
    log(f"wrote {out / (a.name + '.grow.json')} ({rec['seconds'] / 60:.1f} min)")
    return 0


def cmd_targets(a) -> int:
    from layermap.map import select_targets
    from layermap.report import load_map

    for layer, kind in select_targets(load_map(a.map), a.skill, a.k):
        print(layer, kind)
    return 0


def _model_args(r) -> None:
    r.add_argument("--model", required=True)
    r.add_argument("--revision", required=True, help="branch, tag or commit; resolved to a commit hash")
    r.add_argument("--out", required=True)
    r.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    r.add_argument("--device", default="auto")
    r.add_argument("--device-map", default=None, help="auto (accelerate's split) or even (equal weights per GPU)")
    r.add_argument("--max-memory", default=None, help="with --device-map, e.g. 0=9GiB,1=14GiB to balance the GPUs")
    r.add_argument("--max-length", type=int, default=512)
    r.add_argument("--allow-offload", action="store_true", help="let a device map put modules on CPU or disk")
    r.add_argument("--tokenizer", default=None, help="REPO@REV: use this tokenizer (chat template) and generation "
                                                      "settings, e.g. an instruct model's for its base model")
    r.add_argument("--blend", default=None, help="REPO@REV:ALPHA (or DIR:ALPHA): mix in another model of the same "
                                                  "architecture, weights (1-ALPHA)*model + ALPHA*other")


def _stub_squad_metrics() -> None:
    """galician_bench's utils.py imports transformers.data.metrics.squad_metrics, which transformers 5
    removed. Only generation tasks use it; give the import something that fails loudly if used."""
    import importlib.util
    import sys
    import types

    name = "transformers.data.metrics.squad_metrics"
    if name in sys.modules:
        return
    try:
        if importlib.util.find_spec(name) is not None:
            return
    except (ModuleNotFoundError, ValueError):
        pass

    def missing(*_a, **_k):
        raise RuntimeError("squad_metrics is not available in this transformers version")

    for mod in ("transformers.data", "transformers.data.metrics"):
        if mod not in sys.modules:
            try:
                importlib.import_module(mod)
            except ModuleNotFoundError:
                sys.modules[mod] = types.ModuleType(mod)
    stub = types.ModuleType(name)
    def attr(name_: str):
        if name_.startswith("__"):
            raise AttributeError(name_)
        return missing

    stub.__getattr__ = attr
    sys.modules[name] = stub
    sys.modules["transformers.data.metrics"].squad_metrics = stub


def _logits_to(model, device) -> None:
    """lm-eval compares the model's output with the answers on the model's first device; with a
    device map the output layer can sit on another GPU (e.g. Llama, whose lm_head is not tied)."""
    def hook(_m, _inp, out):
        if getattr(out, "logits", None) is not None and out.logits.device != device:
            out.logits = out.logits.to(device)
        return out

    model.register_forward_hook(hook)


def cmd_bench(a) -> int:
    """Score the model (optionally with a saved adapter) on lm-eval tasks, e.g. galician_bench."""
    import json
    from pathlib import Path

    _stub_squad_metrics()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    from layermap.train import load_lora

    sha = _resolve(a)
    if sha is None:
        return 2
    tok, model = _load(a, sha)
    meta = None
    if a.adapter:
        meta = load_lora(model, a.adapter, a.adapter_strength)
        if meta.get("revision") not in (None, sha):
            raise SystemExit(f"error: adapter was trained on revision {meta['revision'][:12]}, model is {sha[:12]}")
        log(f"adapter {a.adapter}: {', '.join(meta['parts'])} (rank {meta['rank']}, strength {a.adapter_strength})")
    _logits_to(model, model.device)
    if a.add_bos:   # lm-eval's own add_bos_token does not reach Gemma's -it tokenizer; the tokenizer's switch does
        tok.add_bos_token = True
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch_size, max_length=a.context)
    tm = TaskManager(include_path=a.include_path) if a.include_path else TaskManager()
    t0 = time.time()
    res = lm_eval.simple_evaluate(model=lm, tasks=a.tasks.split(","), limit=a.limit, task_manager=tm,
                                  num_fewshot=a.fewshot, random_seed=0, numpy_random_seed=0, torch_random_seed=0,
                                  fewshot_random_seed=0, log_samples=a.log_samples)
    secs = time.time() - t0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"name": a.name, "model_id": a.model, "revision": sha, "dtype": a.dtype, "tasks": a.tasks, "limit": a.limit,
           "fewshot": a.fewshot, "context": a.context, "add_bos": a.add_bos, "lm_eval_version": lm_eval.__version__,
           "blend": getattr(a, "blend", None), "tokenizer": getattr(a, "tokenizer", None),
           "adapter": None if meta is None else {"path": str(a.adapter), "parts": meta["parts"], "rank": meta["rank"],
                                                 "steps": meta.get("steps"), "texts": meta.get("texts"), "strength": meta["strength"]},
           "seconds": round(secs, 1), "results": res["results"], "n_samples": {k: v["effective"] for k, v in res["n-samples"].items()},
           "versions": {k: str(v) for k, v in res.get("versions", {}).items()}}
    (out / f"{a.name}.bench.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    if a.log_samples:
        with open(out / f"{a.name}.samples.jsonl", "w", encoding="utf-8") as f:
            for task, rows in sorted(res.get("samples", {}).items()):
                for r in rows:
                    f.write(json.dumps({"task": task, **r}, ensure_ascii=False, default=str) + "\n")
    for task, r in sorted(res["results"].items()):
        accs = {k: v for k, v in r.items() if k.startswith("acc") and isinstance(v, float)}
        log(f"{task}: " + ", ".join(f"{k} {v:.4f}" for k, v in accs.items()))
    log(f"wrote {out / (a.name + '.bench.json')} ({secs / 60:.1f} min)")
    return 0


def cmd_drift(a) -> int:
    """Answer Galician questions and record which language each answer is in."""
    import json
    from pathlib import Path

    from castelao import glotlid
    from layermap.drift import generate_all, summarize
    from layermap.train import load_lora

    sha = _resolve(a)
    if sha is None:
        return 2
    prompts = [t + a.prompt_suffix for t in _read_texts(a.prompts)[: a.limit]]
    detect = glotlid()
    tok, model = _load(a, sha)
    meta = load_lora(model, a.adapter, a.adapter_strength) if a.adapter else None
    t0 = time.time()
    answers = generate_all(model, tok, prompts, a.chat, a.max_new_tokens, a.batch_size, system=a.system)
    summary = summarize(answers, detect)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"name": a.name, "model_id": a.model, "revision": sha, "prompts": a.prompts, "chat": a.chat, "system": a.system,
           "prompt_suffix": a.prompt_suffix, "blend": a.blend, "tokenizer": a.tokenizer, "max_new_tokens": a.max_new_tokens, "adapter": None if meta is None else meta["parts"],
           "adapter_strength": None if meta is None else a.adapter_strength, "seconds": round(time.time() - t0, 1), "summary": summary,
           "answers": [{"prompt": p, "answer": x, "lang": detect(x) if x.strip() else None}
                       for p, x in zip(prompts, answers)]}
    (out / f"{a.name}.drift.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"{a.name}: Galician {summary['galician']:.1%} of {summary['n'] - summary['empty']} answers; "
        + ", ".join(f"{k} {v:.1%}" for k, v in summary["share"].items()) + f"; empty {summary['empty']}")
    return 0


def _probe_texts(paths: list[str]) -> list[str]:
    """Texts from .jsonl files with a text field or probe items (prompt + target)."""
    import json
    from pathlib import Path

    out = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out.append(d["text"] if "text" in d else (d.get("prompt", "") + d["target"]).strip())
    return out


def cmd_steer(a) -> int:
    """Find the Galician direction at every layer, sweep layer x strength on separate questions,
    then test the best settings on the drift questions."""
    import json
    import math
    from pathlib import Path

    import torch

    from castelao import glotlid
    from layermap.drift import answer_nll, generate_all, summarize
    from layermap.steer import language_directions, steering

    sha = _resolve(a)
    if sha is None:
        return 2
    detect = glotlid()
    target, others = _probe_texts(a.target_texts), _probe_texts(a.other_texts)
    sweep_q = _read_texts(a.sweep_prompts)[: a.sweep_limit]
    eval_q = _read_texts(a.eval_prompts)[: a.eval_limit]
    tok, model = _load(a, sha)
    dirs = language_directions(model, tok, target, others, a.batch_size)
    log(f"directions from {len(target)} Galician vs {len(others)} other texts; norm by layer: "
        + ", ".join(f"{i}:{float(v.norm()):.1f}" for i, v in enumerate(dirs) if i % 6 == 0))

    def trial(qs, tokens, layer, strength):
        if strength:
            with steering(model, layer, dirs[layer], strength):
                ans = generate_all(model, tok, qs, a.chat, tokens, a.batch_size)
        else:
            ans = generate_all(model, tok, qs, a.chat, tokens, a.batch_size)
        nll = [x for x in answer_nll(model, tok, qs, ans, a.chat, a.batch_size) if not math.isnan(x)]
        s = summarize(ans, detect)
        return ans, {"layer": layer, "strength": strength, "galician": s["galician"], "share": s["share"],
                     "empty": s["empty"], "nll": sum(nll) / len(nll) if nll else float("inf")}

    layers = [int(x) for x in a.layers.split(",")]
    strengths = [float(x) for x in a.strengths.split(",")]
    _, base = trial(sweep_q, a.sweep_tokens, 0, 0.0)
    log(f"sweep baseline: Galician {base['galician']:.0%}, nll {base['nll']:.2f}")
    sweep = [base]
    for layer in layers:
        for st in strengths:
            _, r = trial(sweep_q, a.sweep_tokens, layer, st)
            sweep.append(r)
            log(f"layer {layer:2d} x{st:g}: Galician {r['galician']:.0%}, nll {r['nll']:.2f}, empty {r['empty']}")
    ok = [r for r in sweep[1:] if r["nll"] <= base["nll"] + a.max_nll_rise and r["empty"] <= len(sweep_q) // 10]
    best = sorted(ok, key=lambda r: (-r["galician"], r["nll"]))[: a.top]
    log("chosen: " + ", ".join(f"layer {r['layer']} x{r['strength']:g}" for r in best) if best else "no setting kept fluency")
    final = []
    for cfg in [{"layer": 0, "strength": 0.0}] + best:
        ans, r = trial(eval_q, a.eval_tokens, cfg["layer"], cfg["strength"])
        r["answers"] = [{"prompt": q, "answer": x, "lang": detect(x) if x.strip() else None} for q, x in zip(eval_q, ans)]
        final.append(r)
        log(f"EVAL layer {r['layer']} x{r['strength']:g}: Galician {r['galician']:.1%} "
            + ", ".join(f"{k} {v:.1%}" for k, v in r["share"].items()) + f"; nll {r['nll']:.2f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dirs, out / f"{a.name}.directions.pt")
    rec = {"name": a.name, "model_id": a.model, "revision": sha, "chat": a.chat, "target_texts": a.target_texts,
           "other_texts": a.other_texts, "max_nll_rise": a.max_nll_rise, "sweep": sweep, "final": final}
    (out / f"{a.name}.steer.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {out / (a.name + '.steer.json')}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="layermap")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="build a layer map for a model")
    _model_args(r)
    r.add_argument("--probes", required=True, help="directory of <skill>.jsonl files")
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--limit", type=int, default=None, help="first N skill and N contrast items per skill")
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--no-gradient", action="store_true")
    r.add_argument("--heads", default=None, help="map the attention heads of these layers instead, e.g. 2 or 2,5")
    r.set_defaults(fn=cmd_run)
    tr = sub.add_parser("train", help="train adapters on chosen parts only, then re-measure the skills")
    _model_args(tr)
    data = tr.add_mutually_exclusive_group(required=True)
    data.add_argument("--texts", help=".jsonl with a text field, or .txt with blank-line paragraphs")
    data.add_argument("--chat-data", help=".jsonl with a messages list per line; only the final reply is learned")
    which = tr.add_mutually_exclusive_group(required=True)
    which.add_argument("--targets", help="parts to train, e.g. 41:mlp,12:mlp")
    which.add_argument("--random", type=int, help="train this many random parts of --kind")
    which.add_argument("--all", action="store_true", help="train every part of --kind")
    tr.add_argument("--kind", default="mlp", choices=["mlp", "attn"])
    tr.add_argument("--exclude", default=None, help="with --random: never draw these, e.g. the targets")
    tr.add_argument("--seed", type=int, default=0, help="which random parts (with --random)")
    tr.add_argument("--data-seed", type=int, default=0, help="order of the training text; keep it equal across runs")
    tr.add_argument("--name", required=True, help="label for the output files")
    tr.add_argument("--rank", type=int, default=16)
    tr.add_argument("--alpha", type=float, default=32)
    tr.add_argument("--steps", type=int, default=200)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--seq-len", type=int, default=512)
    tr.add_argument("--batch-size", type=int, default=2)
    tr.add_argument("--eval-probes", default=None, help="probe directory to measure before and after")
    tr.add_argument("--eval-limit", type=int, default=None)
    tr.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute activations on the way back: much less memory, ~30%% slower (no dropout allowed)")
    tr.add_argument("--eval-texts", default=None, help="held-out text (.jsonl) to measure before and after")
    tr.add_argument("--eval-text-limit", type=int, default=500)
    tr.set_defaults(fn=cmd_train)

    b = sub.add_parser("bench", help="score the model, optionally with a saved adapter, on lm-eval tasks")
    _model_args(b)
    b.add_argument("--tasks", required=True, help="comma-separated lm-eval task or group names")
    b.add_argument("--adapter", default=None, help="NAME.lora.pt from train (NAME.json must sit beside it)")
    b.add_argument("--adapter-strength", type=float, default=1.0, help="multiply the adapter's change (0 = plain model)")
    b.add_argument("--name", required=True)
    b.add_argument("--limit", type=int, default=None, help="items per task (default: all)")
    b.add_argument("--fewshot", type=int, default=0)
    b.add_argument("--batch-size", type=int, default=8)
    b.add_argument("--context", type=int, default=2048, help="longest input in tokens")
    b.add_argument("--include-path", default=None, help="folder of extra task .yaml files")
    b.add_argument("--add-bos", action="store_true",
                   help="start every input with the tokenizer's BOS token (Gemma's -it tokenizer leaves it out)")
    b.add_argument("--log-samples", action="store_true", help="also write every item's prompt and output to NAME.samples.jsonl")
    b.set_defaults(fn=cmd_bench)

    d = sub.add_parser("drift", help="answer Galician questions and detect each answer's language")
    _model_args(d)
    d.add_argument("--prompts", required=True, help=".jsonl with a text field")
    d.add_argument("--adapter", default=None)
    d.add_argument("--adapter-strength", type=float, default=1.0, help="multiply the adapter's change (0 = plain model)")
    d.add_argument("--name", required=True)
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--max-new-tokens", type=int, default=160)
    d.add_argument("--batch-size", type=int, default=8)
    d.add_argument("--chat", action="store_true", help="wrap each prompt in the model's chat template")
    d.add_argument("--system", default=None, help="system message to put before each question (with --chat)")
    d.add_argument("--prompt-suffix", default="", help="text added after each question, e.g. a newline for a model with no chat template")
    d.set_defaults(fn=cmd_drift)

    g = sub.add_parser("grow", help="rank untrained parts by how strongly the chat data pulls on them")
    _model_args(g)
    g.add_argument("--chat-data", required=True, help=".jsonl with a messages list per line; only the final reply counts")
    g.add_argument("--adapter", default=None, help="trained adapter whose parts are left out of the ranking")
    g.add_argument("--kind", default="mlp", choices=["mlp", "attn"])
    g.add_argument("--examples", type=int, default=64)
    g.add_argument("--batch-size", type=int, default=2)
    g.add_argument("--seq-len", type=int, default=512)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--name", required=True)
    g.set_defaults(fn=cmd_grow)

    st = sub.add_parser("steer", help="find the Galician direction per layer and steer generation along it")
    _model_args(st)
    st.add_argument("--target-texts", nargs="+", required=True, help="Galician texts (.jsonl: text, or probe items)")
    st.add_argument("--other-texts", nargs="+", required=True, help="texts in the languages to steer away from")
    st.add_argument("--sweep-prompts", required=True)
    st.add_argument("--eval-prompts", required=True)
    st.add_argument("--name", required=True)
    st.add_argument("--layers", default="6,10,14,18,22,26,30,34,38")
    st.add_argument("--strengths", default="1,2,4")
    st.add_argument("--sweep-limit", type=int, default=40)
    st.add_argument("--sweep-tokens", type=int, default=80)
    st.add_argument("--eval-limit", type=int, default=None)
    st.add_argument("--eval-tokens", type=int, default=160)
    st.add_argument("--top", type=int, default=2)
    st.add_argument("--max-nll-rise", type=float, default=0.5,
                    help="drop settings whose answers are this much less natural (nats/token) than unsteered ones")
    st.add_argument("--batch-size", type=int, default=8)
    st.add_argument("--chat", action="store_true")
    st.set_defaults(fn=cmd_steer)
    t = sub.add_parser("targets", help="print the parts most specific to a skill")
    t.add_argument("map")
    t.add_argument("--skill", required=True)
    t.add_argument("--k", type=int, required=True)
    t.set_defaults(fn=cmd_targets)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
