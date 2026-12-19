# Anchored Compact Deep Kernel Learning (AC-DKL)

Code, data and results for

> O. K. Oyebamiji. *Anchored Compact Deep Kernel Learning.* In: Advances in Neural Networks – ISNN 2027.
> Lecture Notes in Computer Science, Springer (2027).

AC-DKL is a sparse variational deep kernel model whose inducing points are the features of fixed
k-means centers ("anchors") of the training inputs, `z_m = g(x̃_m)`. The anchors are recomputed through
the spectrally normalized extractor `g` at every step, so the inducing points follow the features
but cost no parameters. A compactly supported Wendland kernel gives coverage and exact prior-reversion
guarantees stated in input space.

## Contents

| Folder | What it holds |
|---|---|
| `code/acdkl.py` | Models: AC-DKL and the baselines (SVGP, SV-DKL, PPGPR, DUE, SNGP, deep ensemble), the memory-saving Wendland kernel, parameter and memory counters |
| `code/bench.py` | UCI benchmark with learning-rate selection on validation data; every model and ablation is a named specification |
| `code/ood.py` | Distribution-shift experiment (train on the lower 80% of the first principal component) |
| `code/memory.py` | Training memory per step of the selected configurations |
| `code/scale.py` | Time and memory per step against batch size and number of inducing points (CPU, CUDA or MPS) |
| `code/tests/` | Unit tests (57) |
| `data/` | The nine UCI data sets and the train/test partitions (see `data/README.md`) |
| `results/` | Every result row reported in the paper and the supplementary material (JSON lines) |
| `scripts/make_tables.py` | Rebuilds every table of the paper and the supplement from `results/` |
| `tables/` | The LaTeX tables written by `make_tables.py` |
| `slurm/` | Optional Slurm scripts to time the models on a GPU cluster (not used for the paper) |
| `paper/`, `supplementary/` | The camera-ready paper and the supplementary material (PDF) |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code && python -m pytest -q tests      # about 2 minutes on one CPU core
```

The code runs on CPU, CUDA and Apple MPS (`--device auto|cpu|cuda|mps`). Double precision is used on
CPU and CUDA and single precision on MPS, which has no float64 support. All accuracy results in the
paper were computed on the CPU with one thread.

## Names used in the code

| Specification in `bench.py` | Paper |
|---|---|
| `an256d_nolam` | **AC-DKL** (M = min(256, N) anchors, Wendland kernel, diagonal q(v), predictive log-likelihood) |
| `svgp`, `svdkl`, `ppgpr`, `due`, `sngp`, `de` | Baselines SVGP, SV-DKL, PPGPR, DUE, SNGP, deep ensemble |
| `an64d_nolam` | 64 anchors (matched comparison) |
| `ab_learnedZ64`, `ab_learnedZ` | 64 and 256 inducing points learned in feature space, otherwise identical to AC-DKL |
| `svdkl_lo`, `ppgpr_lo` | SV-DKL and PPGPR with the learning-rate grid {0.003, 0.01} |
| `ab_rbf` | RBF kernel instead of Wendland |
| `ab_learnX` | Anchors learned in input space (as global inducing points) |
| `ab_elbo` | ELBO instead of the predictive log-likelihood |
| `ab_mlp` | Extractor without spectral normalization |
| `an128d_nolam`, `an_mgrid_nolam`, `an256d_2s_nolam` | M = 128, M chosen on validation data, two-scale kernel |
| `rcdkl_c` | 32 learned inducing points with a full covariance (the starting point of the design) |

Other specifications in `bench.py` are from the development of the model and are not reported.

## Reproducing the paper

Partitions 0–2 were used for development and partitions 6–8 only for the test results.
Each command appends to its output file and skips rows that already exist, so it can be resumed.

```bash
cd code
DS="boston concrete energy kin8nm naval power protein wine yacht"

# Table 1 (test partitions)
python bench.py --data_dir ../data --datasets $DS \
  --methods svgp svdkl ppgpr due sngp de an256d_nolam --splits 6 7 8 --out ../results/test.jsonl

# Table 2 (anchors against learned inducing points at M = 64 and 256)
python bench.py --data_dir ../data --datasets $DS \
  --methods an64d_nolam ab_learnedZ64 ab_learnedZ --splits 6 7 8 --out ../results/test.jsonl

# Lower learning rates for SV-DKL and PPGPR
python bench.py --data_dir ../data --datasets boston concrete kin8nm wine yacht \
  --methods svdkl_lo ppgpr_lo --splits 6 7 8 --out ../results/test.jsonl

# Ablations (development partitions)
python bench.py --data_dir ../data --datasets $DS --methods an256d_nolam ab_learnedZ ab_learnX ab_elbo \
  ab_rbf ab_mlp an128d_nolam an_mgrid_nolam an256d_2s_nolam rcdkl_c --splits 0 1 2 --out ../results/development.jsonl

# Distribution shift (three seeds)
python ood.py --data_dir ../data --datasets boston concrete energy kin8nm power yacht \
  --methods svgp svdkl ppgpr due sngp de an256d_nolam ab_rbf --splits 0 1 2 --out ../results/shift.jsonl

# Training memory per step (stored-distance kernel as run, and the recomputing kernel)
python memory.py --data_dir ../data --bench ../results/test.jsonl --out ../results/memory_stored.jsonl
python memory.py --data_dir ../data --bench ../results/test.jsonl --out ../results/memory_recompute.jsonl --recompute

# Tables
cd ../scripts && python make_tables.py --out ../tables
```

Protein dominates the run time on a CPU. `bench.py` allows at most three partitions per call.

### Memory-saving kernel

`acdkl.RECOMPUTE = True` switches to a Wendland kernel that keeps only the scaled features and
recomputes distances in the backward pass (2.2 MB per step on boston instead of 4.1 MB). The gradients
agree with automatic differentiation up to rounding, but a full fit then differs from the reported one
the way a different seed would, so the default is `False` and the reported numbers reproduce exactly.

## Citation

```bibtex
@inproceedings{oyebamiji2027acdkl,
  author    = {Oyebamiji, Oluwole K.},
  title     = {Anchored Compact Deep Kernel Learning},
  booktitle = {Advances in Neural Networks -- ISNN 2027},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2027}
}
```

## Acknowledgments

This work was supported by a DeepMind Fellowship (awarded in 2023). The computations described here were
performed using the University of Birmingham's BlueBEAR HPC service (http://www.birmingham.ac.uk/bear).

## Licence

Code: MIT (see `LICENSE`). Data: see `data/README.md`.
