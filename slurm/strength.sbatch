#!/usr/bin/env bash
#SBATCH --job-name=castelao-strength
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/strength-%j.out
# Turn a chat adapter down: score base Gemma 4 E4B + adapters/chatbase.lora.pt at several strengths, on the same
# 300 items per task as results/base-chat-2026-12-29 and on the 200 drift questions. Strength 0 is base Gemma
# (0.495 mean of 9, cannot chat); strength 1 is chatbase (0.400, 93% Galician answers).
# Usage: [STRENGTHS="0.25 0.5 0.75"] sbatch slurm/strength.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env.local.sh
source "$ROOT/venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
IT=google/gemma-4-E4B-it;  IT_REV=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
BASE=google/gemma-4-E4B;   BASE_REV=11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd
TASKS="belebele_glg_Latn,galcola_fixed,openbookqa_gl,parafrases_gl_fixed,paws_gl,xnli_gl,xstorycloze_gl_fixed,\
truthfulqa_gl_mc1,truthfulqa_gl_mc2,global_piqa_nonparallel_cloze_glg_latn,global_piqa_parallel_cloze_glg_latn"
OUT=outputs/strength
COMMON=(--model "$BASE" --revision "$BASE_REV" --dtype float16 --out "$OUT" --tokenizer "$IT@$IT_REV" --adapter adapters/chatbase.lora.pt)
for s in ${STRENGTHS:-0.25 0.5 0.75}; do
  name=chatbase_s$s
  python -m layermap drift "${COMMON[@]}" --adapter-strength "$s" --prompts bench_tasks/drift_prompts_gl.jsonl --chat \
    --max-new-tokens 160 --batch-size 16 --name "$name" || echo "== drift $name failed"
  for b in 16 8 4; do
    python -m layermap bench "${COMMON[@]}" --adapter-strength "$s" --tasks "$TASKS" --include-path bench_tasks \
      --limit 300 --batch-size "$b" --name "$name" && break
    echo "== bench $name batch $b failed, retrying smaller"
  done
done
python - <<'PY'
import glob, json
nine = ["belebele_glg_Latn", "galcola_fixed", "openbookqa_gl", "parafrases_gl_fixed", "paws_gl", "xnli_gl",
        "xstorycloze_gl_fixed", "truthfulqa_gl_mc1", "truthfulqa_gl_mc2"]
for f in sorted(glob.glob("outputs/strength/*.bench.json")):
    r = json.load(open(f)); res = r["results"]
    d = json.load(open(f.replace(".bench.json", ".drift.json")))["summary"] if glob.glob(f.replace(".bench.json", ".drift.json")) else {}
    print(f'{r["name"]:20} mean9 {sum(res[t]["acc,none"] for t in nine) / 9:.3f}  belebele {res["belebele_glg_Latn"]["acc,none"]:.3f}'
          f'  Galician {d.get("galician", float("nan")):.1%}')
PY
