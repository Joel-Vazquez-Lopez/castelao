import json
import pytest
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
FIX = ROOT / "tests" / "fixtures" / "probes"
TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def run(*args):
    return subprocess.run([sys.executable, "-m", "layermap", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def test_run_tiny_end_to_end(tmp_path):
    r = run("run", "--model", TINY, "--revision", "main", "--probes", str(FIX), "--out", str(tmp_path),
            "--limit", "4", "--dtype", "float32", "--n-boot", "50")
    assert r.returncode == 0, r.stderr[-2000:]
    files = sorted(p.suffix for p in tmp_path.iterdir())
    assert files == [".json", ".md", ".png"]
    js = next(tmp_path.glob("*.json"))
    assert "@" in js.name and "main" not in js.name  # keyed by the resolved hash
    t = run("targets", str(js), "--skill", "gl_lang", "--k", "2")
    assert t.returncode == 0, t.stderr[-2000:]
    lines = t.stdout.strip().splitlines()
    assert len(lines) == 2 and all(l.split()[1] in ("attn", "mlp") for l in lines)


def test_bad_revision_refused(tmp_path):
    r = run("run", "--model", TINY, "--revision", "no-such-branch-xyz", "--probes", str(FIX),
            "--out", str(tmp_path))
    assert r.returncode != 0 and "revision" in r.stderr.lower()
    assert not any(tmp_path.iterdir())


def test_run_with_device_map(tmp_path):
    r = run("run", "--model", TINY, "--revision", "main", "--probes", str(FIX), "--out", str(tmp_path),
            "--limit", "4", "--dtype", "float32", "--n-boot", "50", "--device-map", "auto")
    assert r.returncode == 0, r.stderr[-2000:]
    assert sorted(p.suffix for p in tmp_path.iterdir()) == [".json", ".md", ".png"]


def test_ablation_saved_when_gradients_fail(tmp_path, monkeypatch):
    import layermap.measure
    from layermap.__main__ import main

    def boom(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(layermap.measure, "gradient_scores", boom)
    with pytest.raises(RuntimeError, match="out of memory"):
        main(["run", "--model", TINY, "--revision", "main", "--probes", str(FIX), "--out", str(tmp_path),
              "--limit", "4", "--dtype", "float32", "--device", "cpu", "--n-boot", "50"])
    m = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert m["ablation"] and m["gradient"] == {}


def test_run_heads_of_one_layer(tmp_path):
    r = run("run", "--model", TINY, "--revision", "main", "--probes", str(FIX), "--out", str(tmp_path),
            "--limit", "4", "--dtype", "float32", "--n-boot", "50", "--no-gradient", "--heads", "0")
    assert r.returncode == 0, r.stderr[-2000:]
    m = json.loads(next(tmp_path.glob("*.json")).read_text())
    kinds = [k for _, k in m["parts"]]
    assert kinds[0] == "attn" and "attn.h0" in kinds and "attn.h0+1" in kinds and "attn.-h0" in kinds


def test_train_tiny_end_to_end(tmp_path):
    texts = tmp_path / "t.jsonl"
    texts.write_text("\n".join(json.dumps({"text": "Ola, que tal estás hoxe? Moi ben, grazas."}) for _ in range(20)))
    out = tmp_path / "out"
    for extra, name in ((["--targets", "1:mlp"], "chosen"), (["--random", "1", "--exclude", "1:mlp"], "rand")):
        r = run("train", "--model", TINY, "--revision", "main", "--texts", str(texts), "--out", str(out),
                "--name", name, "--steps", "4", "--seq-len", "8", "--dtype", "float32", "--device", "cpu",
                "--eval-probes", str(FIX), "--eval-limit", "2", "--eval-texts", str(texts), "--eval-text-limit", "3", *extra)
        assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((out / "chosen.json").read_text())
    assert rec["parts"] == ["1:mlp"] and len(rec["losses"]) == 4
    assert set(rec["eval_after"]) == set(rec["eval_before"]) and rec["eval_after"]
    assert json.loads((out / "rand.json").read_text())["parts"] == ["0:mlp"]
    assert (out / "chosen.lora.pt").exists()
    assert set(rec["eval_after"]["gl_heldout_text"]) == {"skill"}


def test_part_seed_does_not_change_data_order(tmp_path):
    texts = tmp_path / "t.jsonl"
    texts.write_text("\n".join(json.dumps({"text": f"Frase número {k} para adestrar un pouco."}) for k in range(30)))
    for seed in ("0", "5"):
        r = run("train", "--model", TINY, "--revision", "main", "--texts", str(texts), "--out", str(tmp_path),
                "--name", f"s{seed}", "--steps", "3", "--seq-len", "8", "--dtype", "float32", "--device", "cpu",
                "--targets", "1:mlp", "--seed", seed, *(["--grad-checkpoint"] if seed == "5" else []))
        assert r.returncode == 0, r.stderr[-2000:]
    a, b = (json.loads((tmp_path / f"s{s}.json").read_text())["losses"] for s in ("0", "5"))
    assert a == b  # also: checkpointing does not change the losses


TINY_TASK = """task: tiny_gl_mc
dataset_path: json
dataset_kwargs:
  data_files:
    test: {data}
test_split: test
output_type: multiple_choice
doc_to_text: "{{{{q}}}}"
doc_to_choice: "{{{{choices}}}}"
doc_to_target: label
metric_list:
  - metric: acc
"""


def test_bench_scores_a_local_task_with_and_without_adapter(tmp_path):
    data = tmp_path / "items.jsonl"
    data.write_text("\n".join(json.dumps({"q": f"Pregunta {k}:", "choices": ["si", "non"], "label": k % 2})
                              for k in range(6)))
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "tiny.yaml").write_text(TINY_TASK.format(data=data))
    texts = tmp_path / "t.jsonl"
    texts.write_text("\n".join(json.dumps({"text": f"Frase número {k} para adestrar."}) for k in range(30)))
    common = ("--model", TINY, "--revision", "main", "--dtype", "float32", "--device", "cpu")
    r = run("train", *common, "--texts", str(texts), "--out", str(tmp_path), "--name", "ad",
            "--steps", "2", "--seq-len", "8", "--targets", "1:mlp", "--lr", "0.05")
    assert r.returncode == 0, r.stderr[-2000:]
    for name, extra in (("base", ()), ("with", ("--adapter", str(tmp_path / "ad.lora.pt")))):
        r = run("bench", *common, "--tasks", "tiny_gl_mc", "--include-path", str(tasks), "--out", str(tmp_path),
                "--name", name, "--batch-size", "2", *extra, *(("--log-samples", "--add-bos") if name == "with" else ()))
        assert r.returncode == 0, r.stderr[-3000:]
    base, withad = (json.loads((tmp_path / f"{n}.bench.json").read_text()) for n in ("base", "with"))
    assert base["adapter"] is None and withad["adapter"]["parts"] == ["1:mlp"]
    assert base["add_bos"] is False and withad["add_bos"] is True
    for rec in (base, withad):
        assert 0 <= rec["results"]["tiny_gl_mc"]["acc,none"] <= 1
        assert rec["n_samples"]["tiny_gl_mc"] == 6
    assert not (tmp_path / "base.samples.jsonl").exists()
    rows = [json.loads(l) for l in (tmp_path / "with.samples.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and {r["task"] for r in rows} == {"tiny_gl_mc"} and all("doc" in r for r in rows)


def test_missing_squad_metrics_gets_a_stub_that_fails_only_when_used():
    import importlib

    from layermap.__main__ import _stub_squad_metrics

    _stub_squad_metrics()
    m = importlib.import_module("transformers.data.metrics.squad_metrics")
    with pytest.raises(RuntimeError, match="not available"):
        m.compute_f1("a", "b")


def test_squad_stub_does_not_pretend_to_have_module_internals():
    import importlib

    from layermap.__main__ import _stub_squad_metrics

    _stub_squad_metrics()
    m = importlib.import_module("transformers.data.metrics.squad_metrics")
    assert not hasattr(m, "__file__")


def test_logits_are_moved_to_the_device_lm_eval_compares_on():
    import torch
    from transformers import AutoModelForCausalLM

    from layermap.__main__ import _logits_to

    if not torch.backends.mps.is_available():
        pytest.skip("needs a second device (MPS)")
    model = AutoModelForCausalLM.from_pretrained(TINY)
    _logits_to(model, torch.device("mps"))
    out = model(input_ids=torch.tensor([[1, 2, 3]]))
    assert out.logits.device.type == "mps"
    assert out["logits"].device.type == "mps"


def test_drift_command_writes_answers_and_languages(tmp_path):
    pytest.importorskip("fasttext")
    prompts = tmp_path / "p.jsonl"
    prompts.write_text("\n".join(json.dumps({"text": t}) for t in ("Ola, que tal estás hoxe?", "Cal é o teu nome?")))
    r = run("drift", "--model", TINY, "--revision", "main", "--dtype", "float32", "--device", "cpu",
            "--prompts", str(prompts), "--out", str(tmp_path), "--name", "d", "--max-new-tokens", "4", "--batch-size", "2")
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "d.drift.json").read_text())
    assert rec["summary"]["n"] == 2 and len(rec["answers"]) == 2
    r = run("drift", "--model", TINY, "--revision", "main", "--dtype", "float32", "--device", "cpu", "--prompt-suffix", "\n",
            "--prompts", str(prompts), "--out", str(tmp_path), "--name", "d2", "--max-new-tokens", "4", "--batch-size", "2")
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "d2.drift.json").read_text())
    assert rec["prompt_suffix"] == "\n" and rec["answers"][0]["prompt"] == "Ola, que tal estás hoxe?\n"
    r = run("drift", "--model", TINY, "--revision", "main", "--dtype", "float32", "--device", "cpu",
            "--blend", f"{TINY}@main:0.5",
            "--prompts", str(prompts), "--out", str(tmp_path), "--name", "d3", "--max-new-tokens", "4", "--batch-size", "2")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "blended" in r.stderr + r.stdout
    assert json.loads((tmp_path / "d3.drift.json").read_text())["blend"] == f"{TINY}@main:0.5"
    r = run("drift", "--model", TINY, "--revision", "main", "--dtype", "float32", "--device", "cpu",
            "--tokenizer", f"{TINY}@main",
            "--prompts", str(prompts), "--out", str(tmp_path), "--name", "d4", "--max-new-tokens", "4", "--batch-size", "2")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "tokenizer and generation settings from" in r.stderr + r.stdout
    assert json.loads((tmp_path / "d4.drift.json").read_text())["tokenizer"] == f"{TINY}@main"


def test_steer_command_sweeps_and_evaluates(tmp_path):
    pytest.importorskip("fasttext")
    gl, pt, qs = tmp_path / "gl.jsonl", tmp_path / "pt.jsonl", tmp_path / "q.jsonl"
    gl.write_text("\n".join(json.dumps({"text": t}) for t in ("Ola, como estás?", "Gústame traballar.")))
    pt.write_text("\n".join(json.dumps({"target": t, "prompt": ""}) for t in ("Olá, como estás?", "Gosto de trabalhar.")))
    qs.write_text("\n".join(json.dumps({"text": t}) for t in ("Que hora é?", "Onde vives?", "Como te chamas?")))
    r = run("steer", "--model", TINY, "--revision", "main", "--dtype", "float32", "--device", "cpu",
            "--target-texts", str(gl), "--other-texts", str(pt), "--sweep-prompts", str(qs), "--eval-prompts", str(qs),
            "--layers", "0,1", "--strengths", "1", "--sweep-tokens", "3", "--eval-tokens", "3", "--batch-size", "3",
            "--max-nll-rise", "100", "--out", str(tmp_path), "--name", "s")
    assert r.returncode == 0, r.stderr[-2500:]
    rec = json.loads((tmp_path / "s.steer.json").read_text())
    assert len(rec["sweep"]) == 1 + 2 and len(rec["final"]) == 1 + 2
    assert rec["final"][0]["strength"] == 0 and len(rec["final"][0]["answers"]) == 3
    assert (tmp_path / "s.directions.pt").exists()
