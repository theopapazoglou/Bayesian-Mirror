# Bayesian-Mirror

This repository contains the code accompanying the paper 
> **Bayesian Mirror for False Discovery Rate Control.**. (https://arxiv.org/abs/2611.38639v1)

It includes the Bayesian mirror implementation, Python ports of the competing methods, and scripts that reproduce the simulation studies, the semi-synthetic study on real expression data and the computational cost comparison.

## Files

| File | Contents |
|---|---|
| `libraries.py` | Third-party imports and version shims |
| `helpers.py` | Designs and data generation, FDP and power, knockoff-type threshold, early stopping, e-BH, plotting |
| `bayesian_mirror.py` | Bayesian mirror: cut-posterior draws, e-values, e-BH aggregation, multi-split procedure for high dimensions |
| `competing_methods.py` | Model-X and derandomised knockoffs, Gaussian mirror, data splitting and multiple data splitting, Nullstrap |
| `simulation.py` | Simulation studies (n = 800, p = 6000): AR(1), block and proxy-twin designs |
| `real_analysis.py` | Semi-synthetic study on the TCGA GBM expression design (n = 538, p = 12042) |
| `timing_one_rep.py` | Run time of every method on one replication of the AR(1) design with rho = 0.4 |

## Installation

```bash
pip install -r requirements.txt
```

## Example implementation

```python
import numpy as np
from bayesian_mirror import bayesian_mirror_multisplit

rng = np.random.default_rng(1884)
# X: n x p design, y: response
selected = bayesian_mirror_multisplit(X, y, q_star=0.1, gamma=0.03, T=1000, rng=rng,
   n_splits=20, split=0.8, early=True)
```

`selected` is a boolean mask over the p predictors.
- `q_star` is the target FDR level.
- `gamma` is the per-iterate level. It must satisfy `q_star > gamma / (1- gamma)`.
- `split` is the screening fraction n1/n.
- `n_splits` is the number of partitions L.

## Reproducing the simulations

```bash
python simulation.py
```

This runs the three studies of the paper with all seven methods.
- AR(1) design, Sigma_jk = rho^|j-k|, rho in {0, 0.2, 0.4, 0.6, 0.8}.
- Block design, blocks of 10 predictors with correlation rho within a block, rho in {0.3, 0.6, 0.9}.
- Proxy-twin design, each signal with 3 null twins of correlation r, r in {0.4, 0.6, 0.8}.

Options:

- `--study` selects `ar`, `block`, `twins` or `all` (default).
- `--reps` sets the number of replications.
- `--n-jobs` sets the number of parallel workers.
- `--seed` sets the base seed.
- `--out-dir` sets the output folder.
- `--quick` runs a small configuration to check that everything works.

Each study writes the per-replicate FDP and power to a CSV file, and boxplots of FDP and power for each design.

## Reproducing the semi-synthetic study

The design is the TCGA glioblastoma (GBM) gene expression data, Affymetrix HT_HG-U133A, Level 3 gene RMA, from the Broad Institute GDAC Firehose (https://gdac.broadinstitute.org). Download the file `GBM.transcriptome__ht_hg_u133a__broad_mit_edu__Level_3__gene_rma__data.data.txt` and run

```bash
python real_analysis.py
```

The options `--reps`, `--n-jobs`, `--seed` and `--out-dir` work as above.

## Reproducing the computational cost

```bash
python timing_one_rep.py
```

It runs every method once on one thread and prints the run time, the number of selections, FDP and power.
