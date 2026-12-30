"""`layermap grow`: rank the parts not yet trained by how strongly the chat data pulls on them."""
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def run(*args):
    return subprocess.run([sys.executable, "-m", "layermap", *args], cwd=ROOT, capture_output=True, text=True)


def test_grow_ranks_every_untrained_part_from_a_trained_adapter(tmp_path):
    chat = tmp_path / "chat.jsonl"
    chat.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Pregunta {k}?"},
                                                         {"role": "assistant", "content": f"Resposta número {k}."}]})
                              for k in range(12)))
    common = ("--model", TINY, "--revision", "main", "--dtype", "float32", "--device", "cpu")
    r = run("train", *common, "--chat-data", str(chat), "--out", str(tmp_path), "--name", "ad",
            "--steps", "2", "--seq-len", "32", "--targets", "1:mlp", "--lr", "0.05")
    assert r.returncode == 0, r.stderr[-2000:]
    r = run("grow", *common, "--chat-data", str(chat), "--adapter", str(tmp_path / "ad.lora.pt"), "--kind", "mlp",
            "--examples", "6", "--batch-size", "2", "--seq-len", "32", "--name", "g", "--out", str(tmp_path))
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads((tmp_path / "g.grow.json").read_text())
    assert rec["trained"] == ["1:mlp"] and rec["examples"] == 6
    ranked = rec["ranking"]
    assert "1:mlp" not in [x["part"] for x in ranked]
    assert len(ranked) >= 1 and all(math.isfinite(x["per_weight"]) and x["per_weight"] > 0 for x in ranked)
    assert [x["per_weight"] for x in ranked] == sorted((x["per_weight"] for x in ranked), reverse=True)
    assert all(x["numel"] > 0 and x["norm"] > 0 for x in ranked)
