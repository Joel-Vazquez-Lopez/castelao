#!/usr/bin/env bash
#SBATCH --job-name=layermap
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=layermap-%j.out
# Usage: MODEL=google/gemma-4-12B REVISION=<hash> [LIMIT=20] sbatch slurm/layermap.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source slurm/env.local.sh
: "${MODEL:?set MODEL}" "${REVISION:?set REVISION}"
[ -d "$ROOT/venv-layermap" ] || { uv venv "$ROOT/venv-layermap" --python 3.12 && uv pip install --python "$ROOT/venv-layermap" -e .; }
source "$ROOT/venv-layermap/bin/activate"
scripts/check_canary.sh probes/data
python -m layermap run --model "$MODEL" --revision "$REVISION" --probes probes/data \
  --out maps/ --dtype bfloat16 --batch-size 16 ${LIMIT:+--limit "$LIMIT"}
nvidia-smi --query-gpu=name,memory.used --format=csv
