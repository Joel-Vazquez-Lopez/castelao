#!/usr/bin/env bash
#SBATCH --job-name=castelao-peft
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/peft-%j.out
# Check that the exported PEFT folder (dist/castelao-v1-hf) gives the same outputs as layermap's own loader on
# the real model, and that Castelao.from_pretrained answers in Galician with it.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env.local.sh
source "$ROOT/venv/bin/activate"
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from layermap.train import load_lora
from castelao import Castelao
IT, REV = "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
tok = AutoTokenizer.from_pretrained(IT, revision=REV)
msgs = [{"role": "user", "content": "Cal é a festa máis antiga de Galicia?"}]
x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()
m = AutoModelForCausalLM.from_pretrained(IT, revision=REV, dtype=torch.bfloat16).cuda().eval()
with torch.no_grad():
    plain = m(input_ids=x).logits.float()
load_lora(m, "adapters/chatmlp.lora.pt")
with torch.no_grad():
    ours = m(input_ids=x).logits.float()
del m; torch.cuda.empty_cache()
m = AutoModelForCausalLM.from_pretrained(IT, revision=REV, dtype=torch.bfloat16).cuda().eval()
p = PeftModel.from_pretrained(m, "dist/castelao-v1-hf").eval()
with torch.no_grad():
    peft = p(input_ids=x).logits.float()
print("max |ours - peft| =", (ours - peft).abs().max().item(), " max |ours - plain| =", (ours - plain).abs().max().item())
print("same next token:", ours[0, -1].argmax().item() == peft[0, -1].argmax().item())
assert (ours - peft).abs().max().item() < 0.05 * (ours - plain).abs().max().item(), "PEFT export differs"
bot = Castelao(p, tok)
for q in ["Cal é a festa máis antiga de Galicia?", "What is the capital of Galicia?"]:
    print("Q:", q, "\nA:", bot.generate([{"role": "user", "content": q}]), "\n")
print("PEFT CHECK OK")
PY
