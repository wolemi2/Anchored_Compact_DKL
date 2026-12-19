#!/bin/bash
# GPU time per step and peak memory on protein (the largest data set), for the camera-ready paper.
# Submit only after the smoke job ends with SMOKE OK:  sbatch --account=YOUR_PROJECT slurm/run_timing.sbatch
#SBATCH --job-name=acdkl-timing
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/timing_%j.out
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
rm -f ../results/scale_cr_gpu.jsonl ../results/scale_cr_gpu_recompute.jsonl ../results/fit_protein_gpu.jsonl
# 1) time per step and peak GPU memory, B in {512, 4096}, M in {64, 256}, 200 timed steps
python scale.py --data_dir ../data --dataset protein --methods an256d_nolam svgp svdkl ppgpr due sngp de --batch 512 4096 --inducing 64 256 --iters 200 --device cuda --out ../results/scale_cr_gpu.jsonl
python scale.py --data_dir ../data --dataset protein --methods an256d_nolam --batch 512 4096 --inducing 64 256 --iters 200 --device cuda --recompute --out ../results/scale_cr_gpu_recompute.jsonl
# 2) one complete fit per model on protein test partition 6 (learning-rate selection + refit), for wall-clock training time
python bench.py --data_dir ../data --datasets protein --methods an256d_nolam svgp svdkl ppgpr due sngp de --splits 6 --device cuda --out ../results/fit_protein_gpu.jsonl
echo "TIMING DONE"; wc -l ../results/scale_cr_gpu.jsonl ../results/scale_cr_gpu_recompute.jsonl ../results/fit_protein_gpu.jsonl
