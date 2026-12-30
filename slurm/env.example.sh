# Copy to slurm/env.local.sh (git-ignored) and fill in. Never commit cluster paths or account names.
export ROOT=/path/to/your/project/storage/castelao      # big files live here, not in $HOME
export SBATCH_ACCOUNT=your-project-id
export UV_CACHE_DIR=$ROOT/.cache/uv
export HF_HOME=$ROOT/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
module load uv 2>/dev/null || true
