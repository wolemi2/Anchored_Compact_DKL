#!/bin/bash
# Run once on a login node of a Slurm cluster, from the bundle root (the folder holding code/, data/, slurm/):
#     bash slurm/setup_env.sh
# The environment goes in <bundle root>/venv and pip keeps no cache, so nothing is written to $HOME.
set -eo pipefail
[ -d code ] && [ -d slurm ] || { echo "Run this from the bundle root (the folder with code/ and slurm/)"; exit 1; }
module purge  # load your cluster's Python and CUDA modules here, for example
# module load Python/3.11 CUDA/12.1
export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python -m venv "$PWD/venv"
source "$PWD/venv/bin/activate"
pip install --upgrade pip
pip install "torch>=2.1" numpy scikit-learn pytest
python -c "import torch; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
mkdir -p logs results
echo "Environment ready. Next:  sbatch --account=YOUR_PROJECT slurm/smoke_gpu.sbatch"
