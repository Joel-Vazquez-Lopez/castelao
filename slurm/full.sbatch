#!/usr/bin/env bash
#SBATCH --job-name=castelao-full
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/full-%j.out
# Every item (no limit) of Carballo's suite (Rodríguez, Suárez & Gamallo, Findings of ACL 2025, Table 2), with
# the same harness for every model: lm-eval 0.4.13, zero-shot, no chat template, float16, Gemma inputs with <bos>.
# SUITE=mc: the 9 multiple-choice tasks + Global PIQA.  SUITE=gen: the writing tasks (every answer kept).
# Usage: SUITE=mc sbatch slurm/full.sbatch ; SUITE=gen sbatch slurm/full.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env.local.sh
source "$ROOT/venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IT=google/gemma-4-E4B-it;  IT_REV=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
BASE=google/gemma-4-E4B;   BASE_REV=11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd
CARB=proxectonos/Llama-3.1-Carballo-Instr3; CARB_REV=546d2e16fd18e177ff8121125095713c9cabf74c
case "${SUITE:?set SUITE=mc or gen}" in
  mc)  TASKS="belebele_glg_Latn,galcola_fixed,openbookqa_gl,parafrases_gl_fixed,paws_gl,xnli_gl,xstorycloze_gl_fixed,\
truthfulqa_gl_mc1,truthfulqa_gl_mc2,global_piqa_nonparallel_cloze_glg_latn,global_piqa_parallel_cloze_glg_latn"; EXTRA=() ;;
  gen) TASKS=mgsm_direct_gl,summarization_gl_fixed,truthfulqa_gl_gen; EXTRA=(--log-samples) ;;
esac
OUT=outputs/full_$SUITE
run() {  # name model revision [extra...]
  local name=$1 model=$2 rev=$3; shift 3
  for b in 16 8 4; do
    python -m layermap bench --model "$model" --revision "$rev" --dtype float16 --out "$OUT" --tasks "$TASKS" \
      --include-path bench_tasks --batch-size "$b" --name "$name" "${EXTRA[@]}" "$@" && return 0
    echo "== $name batch $b failed, retrying smaller"
  done
  echo "== $name failed"
}
run v1       "$IT"   "$IT_REV"   --add-bos --adapter adapters/chatmlp.lora.pt
run carballo_instr3 "$CARB" "$CARB_REV"
run gemma_it "$IT"   "$IT_REV"   --add-bos
[ "$SUITE" = mc ] && run gemma_base "$BASE" "$BASE_REV"
python - <<'PY'
import glob, json, os
for f in sorted(glob.glob(f"outputs/full_{os.environ['SUITE']}/*.bench.json")):
    r = json.load(open(f))
    print(r["name"], r["n_samples"], {t: {k: round(v, 3) for k, v in m.items() if isinstance(v, float) and "stderr" not in k}
                                      for t, m in r["results"].items()})
PY
