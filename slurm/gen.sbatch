#!/usr/bin/env bash
#SBATCH --job-name=castelao-gen
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/gen-%j.out
# The writing half of the Carballo paper's suite (see docs/carballo-paper-suite.md and kaggle/paper_gen.ipynb):
# mgsm_direct_gl, summarization_gl_fixed, truthfulqa_gl_gen; zero-shot, no chat template, at most 200 items per
# task, every answer kept (--log-samples). Same harness for every model.
# Usage: sbatch slurm/gen.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env.local.sh
source "$ROOT/venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
IT=google/gemma-4-E4B-it;  IT_REV=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
BASE=google/gemma-4-E4B;   BASE_REV=11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd
CARB=proxectonos/Llama-3.1-Carballo-Instr3; CARB_REV=546d2e16fd18e177ff8121125095713c9cabf74c
TASKS=mgsm_direct_gl,summarization_gl_fixed,truthfulqa_gl_gen
OUT=outputs/gen
run() {  # name model revision [extra...]
  local name=$1 model=$2 rev=$3; shift 3
  for b in 16 8 4; do
    if python -m layermap bench --model "$model" --revision "$rev" --dtype float16 --out "$OUT" --tasks "$TASKS" \
        --include-path bench_tasks --limit 200 --batch-size "$b" --log-samples --name "$name" "$@"; then return 0; fi
    echo "== $name batch $b failed, retrying smaller"
  done
  return 1
}
run v1_gen "$IT" "$IT_REV" --adapter adapters/chatmlp.lora.pt || true
run carballo_instr3_gen "$CARB" "$CARB_REV" || true
run chatbase_gen "$BASE" "$BASE_REV" --tokenizer "$IT@$IT_REV" --adapter adapters/chatbase.lora.pt || true
python - <<'PY'
import glob, json
for f in sorted(glob.glob("outputs/gen/*.bench.json")):
    r = json.load(open(f))
    print(r["name"], {t: {k: round(v, 3) for k, v in m.items() if isinstance(v, float) and "stderr" not in k}
                      for t, m in r["results"].items()})
PY
