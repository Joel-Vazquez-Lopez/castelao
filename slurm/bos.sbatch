#!/usr/bin/env bash
#SBATCH --job-name=castelao-bos
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/bos-%j.out
# Gemma 4's -it tokenizer does not add <bos>, and lm-eval scores without a chat template, so every earlier
# benchmark of the instruct model, v1 and chatbase (which borrows the -it tokenizer) ran without <bos>.
# Re-score them with --add-bos on the same 300 items per task; Carballo-Instr3 (its tokenizer adds <bos>) as is.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env.local.sh
source "$ROOT/venv/bin/activate"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IT=google/gemma-4-E4B-it;  IT_REV=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
BASE=google/gemma-4-E4B;   BASE_REV=11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd
CARB=proxectonos/Llama-3.1-Carballo-Instr3; CARB_REV=546d2e16fd18e177ff8121125095713c9cabf74c
TASKS="belebele_glg_Latn,galcola_fixed,openbookqa_gl,parafrases_gl_fixed,paws_gl,xnli_gl,xstorycloze_gl_fixed,\
truthfulqa_gl_mc1,truthfulqa_gl_mc2,global_piqa_nonparallel_cloze_glg_latn,global_piqa_parallel_cloze_glg_latn"
OUT=outputs/bos
run() {  # name model revision [extra...]
  local name=$1 model=$2 rev=$3; shift 3
  for b in 16 8 4; do
    python -m layermap bench --model "$model" --revision "$rev" --dtype float16 --out "$OUT" --tasks "$TASKS" \
      --include-path bench_tasks --limit 300 --batch-size "$b" --name "$name" "$@" && return 0
  done
  echo "== $name failed"
}
TOKIT=(--tokenizer "$IT@$IT_REV")
run it_bos        "$IT" "$IT_REV" --add-bos
run v1_bos        "$IT" "$IT_REV" --add-bos --adapter adapters/chatmlp.lora.pt
run chatbase_bos  "$BASE" "$BASE_REV" --add-bos "${TOKIT[@]}" --adapter adapters/chatbase.lora.pt
run chatbase_s0.5_bos "$BASE" "$BASE_REV" --add-bos "${TOKIT[@]}" --adapter adapters/chatbase.lora.pt --adapter-strength 0.5
run base_itok_bos "$BASE" "$BASE_REV" --add-bos "${TOKIT[@]}"
run carballo_instr3_300 "$CARB" "$CARB_REV"
python - <<'PY'
import glob, json
nine = ["belebele_glg_Latn", "galcola_fixed", "openbookqa_gl", "parafrases_gl_fixed", "paws_gl", "xnli_gl",
        "xstorycloze_gl_fixed", "truthfulqa_gl_mc1", "truthfulqa_gl_mc2"]
for f in sorted(glob.glob("outputs/bos/*.bench.json")):
    r = json.load(open(f)); res = r["results"]
    print(f'{r["name"]:22} mean9 {sum(res[t]["acc,none"] for t in nine) / 9:.3f}  '
          + "  ".join(f'{t.split("_")[0][:9]} {res[t]["acc,none"]:.3f}' for t in nine))
PY
