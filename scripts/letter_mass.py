"""Where does probability go right after 'Answer:' in Belebele-gl? Base vs adapter."""
import json, sys
from collections import Counter

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/Users/joelvazquezlopez/Research/castelao")
from layermap.train import load_lora, remove_lora

model_id, adapter, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
ds = load_dataset("proxectonos/belebele_gl", split="train").select(range(n))
letters = [tok(" " + c, add_special_tokens=False).input_ids[-1] for c in "ABCD"]


def run():
    mass, picks, right = [], Counter(), 0
    for d in ds:
        p = (f"P: {d['flores_passage']}\nQ: {d['question'].strip()}\nA: {d['mc_answer1']}\nB: {d['mc_answer2']}\n"
             f"C: {d['mc_answer3']}\nD: {d['mc_answer4']}\nAnswer:")
        ids = tok(p, return_tensors="pt").input_ids
        with torch.no_grad():
            pr = model(input_ids=ids).logits[0, -1].float().softmax(-1)
        lp = pr[letters]
        mass.append(float(lp.sum()))
        k = int(lp.argmax())
        picks["ABCD"[k]] += 1
        right += k == int(d["correct_answer_num"]) - 1
        top = tok.decode(int(pr.argmax()))
    return sum(mass) / len(mass), dict(sorted(picks.items())), right / n, top


print("base   ", run())
load_lora(model, adapter)
print("adapter", run())
