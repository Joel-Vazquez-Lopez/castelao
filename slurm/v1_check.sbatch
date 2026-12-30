#!/usr/bin/env bash
#SBATCH --job-name=castelao-v1check
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/v1check-%j.out
# Re-scores Castelao v1 (gemma-4-E4B-it + adapters/chatmlp.lora.pt) on the same 300 items per task as the
# Kaggle run in results/blend-2026-12-29/v1_300.bench.json, to check a new cluster gives the same numbers.
# Usage: sbatch slurm/v1_check.sbatch   (needs slurm/env.local.sh and $ROOT/venv, see slurm/env.example.sh)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env.local.sh
source "$ROOT/venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
# tests run before submitting (about 11 min, CPU only): python -m pytest -q tests
scripts/check_canary.sh probes/data train_data
IT=google/gemma-4-E4B-it
IT_REV=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
TASKS="belebele_glg_Latn,galcola_fixed,openbookqa_gl,parafrases_gl_fixed,paws_gl,xnli_gl,xstorycloze_gl_fixed,\
truthfulqa_gl_mc1,truthfulqa_gl_mc2,global_piqa_nonparallel_cloze_glg_latn,global_piqa_parallel_cloze_glg_latn"
OUT=outputs/v1check
for b in 16 8 4; do
  if python -m layermap bench --model "$IT" --revision "$IT_REV" --dtype float16 --out "$OUT" \
      --tasks "$TASKS" --include-path bench_tasks --limit 300 --batch-size "$b" \
      --adapter adapters/chatmlp.lora.pt --name v1_300; then break; fi
  echo "== batch $b failed, retrying smaller"
done
python - <<'EOF'
import json
new = json.load(open("outputs/v1check/v1_300.bench.json"))["results"]
nine = ["belebele_glg_Latn", "galcola_fixed", "openbookqa_gl", "parafrases_gl_fixed", "paws_gl", "xnli_gl",
        "xstorycloze_gl_fixed", "truthfulqa_gl_mc1", "truthfulqa_gl_mc2"]
try:
    old = json.load(open("results/blend-2026-12-29/v1_300.bench.json"))["results"]
except FileNotFoundError:
    old = {}
for t in new:
    a = new[t].get("acc,none", float("nan")); b = old.get(t, {}).get("acc,none", float("nan"))
    print(f"{t:42} new {a:.3f}  kaggle {b:.3f}  diff {a - b:+.3f}")
print("mean of 9: new %.3f" % (sum(new[t]["acc,none"] for t in nine) / 9))
EOF
nvidia-smi --query-gpu=name,memory.used --format=csv
