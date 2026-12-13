# A Framework for Characterising Dataset-Level Uncertainty in Experimental Condition-Monitoring Datasets: A Rolling-Element Bearing Case Study

This repository contains the code and the feature tables of the paper

> Ayomide D. Osetoba, Stephan Schmidt and Daniel N. Wilke, "A Framework for Characterising
> Dataset-Level Uncertainty in Experimental Condition-Monitoring Datasets: A Rolling-Element Bearing
> Case Study", *Journal of Dynamics, Monitoring and Diagnostics*.

Experimental condition-monitoring datasets contain dataset-level uncertainty: the variation in the
recorded data that comes from how the data were generated, and not from the health of the machine.
The paper proposes a four-stage framework to characterise this uncertainty from repeated
measurements, controlled interventions and repeated test sessions, and demonstrates it on a
rolling-element bearing dataset. The code in this repository carries out the case study of the
paper: it extracts squared envelope spectrum (SES) features from the raw vibration recordings,
computes the feature-space indicators with their statistical assessment and the task check, and
produces the data figures and tables of the paper and of its supplementary material.

## Repository contents

| File or folder | Content |
|---|---|
| `uncertainty_core.py` | All classes: configuration, data loading, signal processing, indicators, statistics and plotting |
| `01_extract_features.ipynb` | Feature extraction from the raw recordings and peak-verification figures |
| `02_analysis.ipynb` | Indicators, bootstrap, jackknife and permutation test, variance components and global test, task check, normalised features and the checks of the supplementary material |
| `03_paper_figures.ipynb` | Data figures of the paper and of the supplementary material, from the saved tables |
| `outputs/features/` | Feature tables of the case study (160 full-signal rows and 1600 segment rows) |
| `outputs/tables/` | Result tables of the unnormalised features; `design_checks/` holds the checks of Supplementary Section S6 |
| `outputs/tables_normalised/` | Result tables of the normalised features (SES divided by the mean square of the signal) |
| `outputs/figures/` | Data figures (PNG, and PDF where used in the paper) |
| `outputs/peak_verification/` | SES of every recording with the selected 1×BPFO and 2×BPFO peaks |
| `requirements.txt` | Python packages |

## Case-study dataset

The dataset was recorded on the bearing test bench of the Centre for Asset Integrity Management
(C-AIM) at the University of Pretoria, with a Timken 32005X-90KB3 tapered roller bearing as the
target bearing (Section 3 of the paper). Two health states were tested: a healthy bearing and a
bearing with a seeded outer-race fault. Each health state was tested in four test sessions (T1 to
T4) on different days, and each session contains four intervention cases (C1 to C4) with five
recordings each (R1 to R5). Each recording lasts 10 s and was sampled at 48 kHz at a nominal shaft
speed of 2000 rpm. An assembly state is one intervention case within one test session, so each
health state has 16 assembly states and 80 recordings.

| Case | Intervention |
|---|---|
| C1 | Baseline: recorded after installation of the target bearing, before any intervention |
| C2 | Preload removal and refitting: the preload was removed, a visual inspection was made and the preload was refitted, without removing the bearing |
| C3 | Inner race removal and refitting: the preload and the inner race, with the rolling elements, were removed and refitted, while the outer race stayed in the housing |
| C4 | Full bearing removal and refitting: the preload and the complete bearing were removed and refitted |

Within a session, the cases were carried out in the order C1 to C4, so each intervention was applied
to the assembly left by the previous case.

The feature tables in `outputs/features/` contain everything needed to reproduce the results of the
paper. The raw recordings are not part of this repository. `01_extract_features.ipynb` reads them
from the folder layout below, with one Excel file per recording and the analysed $x$-axis signal in
the `X - Axis` column, from row 50 of the sheet:

```
<DATA_ROOT>/
    Healthy/  Test 1 ... Test 4/  Baseline | Visual | No Outerrace | Outerrace /  Test 1.xlsx ... Test 5.xlsx
    Damage/   Test 1 ... Test 4/  Baseline | Visual | No Outerrace | Outerrace /  Test 1.xlsx ... Test 5.xlsx
```

The folders `Baseline`, `Visual`, `No Outerrace` and `Outerrace` hold the cases C1, C2, C3 and C4,
and the files `Test 1.xlsx` to `Test 5.xlsx` the recordings R1 to R5.

## Reproducing the results

The code was written for Python 3.10 or later. The packages are listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The results are produced in three steps, and all outputs are written to `outputs/`:

1. `01_extract_features.ipynb` reads the raw recordings and writes the feature tables and the
   peak-verification figures. This is the only step that needs the raw data. Since the feature
   tables are included in `outputs/features/`, the next two steps can be run without it.
2. `02_analysis.ipynb` computes every indicator, test and check from the feature tables and writes
   the result tables.
3. `03_paper_figures.ipynb` produces the data figures from the feature and result tables.

The random seed of every resampling and synthetic analysis is fixed in the `Config` class, so a
run reproduces the numbers of the paper.

## Figures and tables of the paper

| Item in the paper | Notebook | Output |
|---|---|---|
| Fig. 5, SES with the selected peaks | 01 | `peak_verification/peaks_{healthy,damaged}_T2_C1_R1_full.png` |
| Figs. 6 and 7, spread within each assembly state of session T2 | 03 | `figures/fig_within_case_*_T2_C*.pdf` |
| Fig. 8, covariance dispersion of every assembly state | 03 | `figures/fig_heatmap_D_sigma_*.png` |
| Fig. 9, covariance against convex-hull dispersion | 03 | `figures/fig_dispersion_comparison.pdf` |
| Fig. 10, centroid shift across the cases of session T2 | 03 | `figures/fig_across_case_*_T2_*.pdf` |
| Fig. 11, centroid shift of every intervention | 03 | `figures/fig_heatmap_S_*.png` |
| Fig. 12, effect size with bootstrap intervals | 03 | `figures/fig_rho_sigma_intervals_grid.pdf` |
| Fig. 13, assembly-state centroids used in the task check | 03 | `figures/fig_cluster_map_*.pdf` |
| Table 2, detected centroid shifts | 02 | `tables/inference.csv`, `tables_normalised/inference.csv` |
| Table 3, variance components and global test | 02 | `tables/variance_components.csv`, `tables/global_test.csv` |
| Table 4, task check | 02 | `tables/task_check.csv` |
| Fig. S1 and Table S1, screening threshold | 02, 03 | `tables/screening_sweep.csv`, `tables/screening_summary.csv`, `figures/fig_S_screening_sweep_*.pdf` |
| Figs. S2 and S3 and Table S2, synthetic checks | 02, 03 | `tables/synthetic_check*.csv`, `tables/design_checks/synthetic_elongated.csv`, `figures/fig_S_calibration*.pdf` |
| Fig. S4, sample-size effect on the hull dispersion | 02, 03 | `tables/sample_size_check.csv`, `figures/fig_subsample_*.pdf` |
| Fig. S5, jackknife intervals of the hull dispersion | 02, 03 | `tables/inference.csv`, `figures/fig_interval_D_hull_*.pdf` |
| Fig. S6 and Table S3, normalised features | 02, 03 | `tables_normalised/`, `figures/fig_variant_comparison_rho_sigma.pdf` |
| Tables S4 and S5 and Supplementary Section S6, design checks | 02 | `tables/design_checks/` |

Figs. 1 to 3 are schematic figures and Fig. 4 shows photographs of the test bench; they are not
produced by the code. Table 1 lists the characteristic frequencies of the bearing.

## Processing settings

| Setting | Value |
|---|---|
| Envelope | Squared envelope from the analytic signal (Hilbert transform), mean removed |
| Spectrum | FFT with $N_{\mathrm{FFT}}=2^{22}$ points, no window, one-sided and scaled by $2/N$, with $N$ the number of samples |
| Fault frequency | BPFO = 276.27 Hz at the nominal shaft speed of 2000 rpm |
| Features | $A_1$ and $A_2$, the largest SES values within ±5 Hz of 1×BPFO and 2×BPFO |
| Signal lengths | Full 10 s recording, and ten non-overlapping 1 s segments |
| Normalised features | $A_1$ and $A_2$ divided by the mean square $\mathrm{RMS}^2$ of the analysed signal or segment |
| Hull screening | Points beyond 85% of the largest distance from the centroid are removed before the convex hull is computed, for the segmented sets only |

All settings are defined in the `Config` class of `uncertainty_core.py`.

## Indicators

| Symbol | Definition |
|---|---|
| $D_{\mathrm{hull}}$ | Convex-hull dispersion, the square root of the area of the convex hull of a set of feature points |
| $D_\Sigma$ | Covariance dispersion, $(\det\hat\Sigma)^{1/4}$ of the sample covariance of a set |
| $S$ | Centroid shift, the distance between the centroids of case $C_j$ and of C1 in the same test session |
| $S_M$ | Mahalanobis centroid shift, the same distance measured with the pooled covariance of C1 and $C_j$ |
| $\rho_\Sigma$ | Effect size, $S/D_{\Sigma,\mathrm{pool}}$, with the pooled covariance of C1 and $C_j$ |
| $s_r$, $s_I$ | Repeatability and intermediate precision standard deviations (ISO 5725) |
| $\Delta/\delta$ | Task check: separation of the healthy and damaged assembly-state centres relative to the largest distance between two centres of the same health state |

Whole recordings are the unit of repetition in the bootstrap and in the exact permutation test, also
for the segmented signals.

## Citation

If you use this code or the feature tables, please cite the paper:

```bibtex
@article{Osetoba_DatasetLevelUncertainty,
  author  = {Osetoba, Ayomide D. and Schmidt, Stephan and Wilke, Daniel N.},
  title   = {A Framework for Characterising Dataset-Level Uncertainty in Experimental
             Condition-Monitoring Datasets: A Rolling-Element Bearing Case Study},
  journal = {Journal of Dynamics, Monitoring and Diagnostics},
  year    = {},
  doi     = {}
}
```

The year, volume and DOI will be added on publication.

<!--
## Licence

The code is released under the MIT licence; see `LICENSE`.
-->

## Contact

Ayomide D. Osetoba, Centre for Asset Integrity Management, Department of Mechanical and Aeronautical
Engineering, University of Pretoria (ayomide.osetoba@tuks.co.za).
