#!/bin/bash
# Ten-minute GPU check. Submit first:  sbatch --account=YOUR_PROJECT slurm/smoke_gpu.sbatch
#SBATCH --job-name=acdkl-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/smoke_%j.out
set -eo pipefail
module purge  # load your cluster's Python and CUDA modules here, for example
# module load Python/3.11 CUDA/12.1
cd "$SLURM_SUBMIT_DIR"
[ -f venv/bin/activate ] || { echo "No environment: run  bash slurm/setup_env.sh  from the bundle root first"; exit 1; }
source venv/bin/activate
export PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
mkdir -p logs results
cd code
python -c "import torch; assert torch.cuda.is_available(), \"no GPU visible\"; print(\"torch\", torch.__version__, torch.cuda.get_device_name())"
python -m pytest -q tests
rm -f ../results/smoke_scale.jsonl ../results/smoke_bench.jsonl
python scale.py --data_dir ../data --dataset protein --methods an256d_nolam svgp svdkl ppgpr due sngp de --batch 512 --inducing 64 --iters 3 --device cuda --out ../results/smoke_scale.jsonl
python scale.py --data_dir ../data --dataset protein --methods an256d_nolam --batch 512 --inducing 64 --iters 3 --device cuda --recompute --out ../results/smoke_scale.jsonl
python bench.py --data_dir ../data --datasets yacht --methods an256d_nolam svdkl --splits 6 --iters 20 --device cuda --out ../results/smoke_bench.jsonl
python - <<'PY'
import json
s = [json.loads(l) for l in open("../results/smoke_scale.jsonl")]
b = [json.loads(l) for l in open("../results/smoke_bench.jsonl")]
assert len(s) == 8 and all(r["device"] == "cuda" and "peak_kb" in r for r in s), s
assert len(b) == 2 and all(r["device"] == "cuda" for r in b), b
print("SMOKE OK", len(s), "timing rows and", len(b), "fits on", s[0]["gpu"])
PY
