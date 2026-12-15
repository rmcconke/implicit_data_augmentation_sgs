# Rotational equivariance and locality in data-driven subgrid-scale closures

Code, configurations and trained models for the paper of the same title, published in Computer Methods in Applied Mechanics and Engineering ([10.1016/j.cma.2026.119690](https://doi.org/10.1016/j.cma.2026.119690); preprint [arXiv:2607.26850](https://arxiv.org/abs/2607.26850)), archived on Zenodo ([10.5281/zenodo.25202109](https://doi.org/10.5281/zenodo.25202109)). The models are trained with a rotation-invariant loss (the mean squared error of the orthonormal-basis coefficients of the deviatoric SGS stress, `src/deviatoric.py`); these runs have barcodes starting with `26_09`, except the depth sweeps of Appendix A in `outputs/depth_ESCNN` and `outputs/depth_CNNaug`, which start with `26_12`.

We used `uv`. To set up the environment and install requirements:
```
uv sync
```

# To get Dataset:
We have included scripts we used to download data from the Johns Hopkins Turbulence Database. See the `dataset_creation/` folder. The data paths in `src/global_config.py`, `dataset_creation/` and the run configs point to our cluster and must be edited for another machine.

# Configurations
`configs/sweeps/` is the authoritative set of configurations for the models in the paper (parameter sweeps, data-size sweeps, seeds, filter ratios and the box-mean normalization control), with `configs/middle/` for the channel-centre models of Table 3. Sweeps are run with `src/sweep.py` and single models with `src/train.py`. On our Slurm cluster, the `26_09` runs were launched as job arrays by `sbatch_campaign.sh` from `campaign_manifest.txt` and `campaign_manifest_phase2.txt`, which together list every `26_09` run, and the depth sweeps by `run_paper_sweeps.sh` through `sbatch_sweep_gpu.sh` and `sbatch_training_gpu.sh`. `sbatch_datasets.sh` builds the box-mean and filter-ratio datasets, and the other `sbatch_*.sh` scripts run the GPU analyses listed in `analysis/README.md`.

The depth sweeps of Appendix A (Figs. 8 and 9) are in `configs/sweeps/depth/`, one config per depth and width. Depth 4 is not repeated there; it comes from the parameter sweeps.

# Tests
`python -m pytest tests/`. The memorization and training-loop tests need a GPU and are skipped without one.

# Model weights:
See the `outputs/` folder for the trained models, one directory per run with its config, training log, checkpoint and `eval_results.npy`. There are also intermediate plots in these folders. Each sweep folder has a `sweep_results.csv` aggregated from the `26_09` runs with `src/analyze_sweep.py <sweep folder> --prefix 26_09`.

The depth-sweep runs in `outputs/depth_ESCNN` and `outputs/depth_CNNaug` include everything except their checkpoints (5.7 GB in all), which are available on request. The evaluation of the depth-8, width-64 ESCNN (`*busy_muskox*`) stores only the validation loss and parameter count, computed with `analysis/val_loss_only.py`, because the full evaluation exceeded its time limit.

The two largest ESCNN checkpoints (2,955,456 and 740,448 parameters; `outputs/ESCNN_params/*moved_bison*` and `outputs/ESCNN_params/*tops_bison*`, 848 MB and 247 MB) exceed GitHub's file size limit and are not included. Their configs, logs and evaluation results are included, and the checkpoints are available on request.

# Reproducing the tables and figures
`analysis/README.md` maps each table, figure and quoted number in the paper to the script and command that produces it.

# Citation
R. McConkey, J. Balla, E. Hofgard, T. Smidt and A. Bodner, Rotational equivariance and locality in data-driven subgrid-scale closures, Computer Methods in Applied Mechanics and Engineering 465 (2027) 119690. [doi:10.1016/j.cma.2026.119690](https://doi.org/10.1016/j.cma.2026.119690).

```
@article{McConkey2026equivariance,
  title   = {Rotational equivariance and locality in data-driven subgrid-scale closures},
  author  = {McConkey, Ryley and Balla, Julia and Hofgard, Elyssa and Smidt, Tess and Bodner, Abigail},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {465},
  pages   = {119690},
  year    = {2027},
  doi     = {10.1016/j.cma.2026.119690}
}
```

# License
MIT, see `LICENSE`.
