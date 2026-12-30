"""Turn a saved adapter (NAME.lora.pt + NAME.json from `layermap train`) into a standard PEFT LoRA
folder, so anyone can load it with `PeftModel.from_pretrained(base, folder)`."""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch


def to_peft(lora_pt, out_dir) -> Path:
    from safetensors.torch import save_file

    lora_pt, out = Path(lora_pt), Path(out_dir)
    meta = json.loads(lora_pt.with_name(lora_pt.name.removesuffix(".lora.pt") + ".json").read_text(encoding="utf-8"))
    state = torch.load(lora_pt, map_location="cpu")
    tensors, modules = {}, set()
    for key, val in state.items():
        name, which = key.rsplit(".", 1)            # e.g. model.layers.1.mlp.up_proj, A
        modules.add(name)
        tensors[f"base_model.model.{name}.lora_{which}.weight"] = val.contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": meta.get("model_id"),
        "revision": meta.get("revision"), "r": meta["rank"], "lora_alpha": meta["alpha"], "lora_dropout": 0.0,
        "bias": "none", "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True,
        "use_rslora": False, "use_dora": False, "modules_to_save": None,
        # exact module paths, so nothing outside the trained parts gets an adapter
        "target_modules": "^(" + "|".join(re.escape(m) for m in sorted(modules)) + ")$",
    }
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return out
