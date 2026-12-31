# A Framework for Characterising Dataset-Level Uncertainty in Experimental Condition-Monitoring Datasets: A Rolling-Element Bearing Case Study

This repository contains the code, the computed features and the figures of the paper

> Ayomide D. Osetoba, Stephan Schmidt and Daniel N. Wilke, "A Framework for Characterising Dataset-Level Uncertainty in Experimental Condition-Monitoring Datasets: A Rolling-Element Bearing Case Study", submitted to the *Journal of Dynamics, Monitoring and Diagnostics*.

Dataset-level uncertainty is the variation in the recorded data, and in the diagnostic features computed from these data, for an unchanged health state (e.g., after a machine is reassembled). This uncertainty is generally not considered, although it could affect the conclusions drawn from an experimental dataset. The paper proposes a framework for characterising this uncertainty in four stages, namely experimental design, feature computation, quantification and assessment. The framework tests whether the differences between assemblies are statistically significant and assesses whether the uncertainty is negligible, ambiguous or influential for the diagnostic task. It is demonstrated on a dataset of a healthy and a damaged rolling-element bearing, and the code in this repository reproduces the results of this case study.

## Contents

| File or folder | Content |
|---|---|
| `uncertainty_core.py` | Code of the four stages, the additional checks and the figures |
| `01_extract_features.ipynb` | Stage 2, computes the features from the raw recordings |
| `02_analysis.ipynb` | Stages 3 and 4, computes all the tables and the values given in the text |
| `03_paper_figures.ipynb` | Draws Figs. 5 to 11 |
| `outputs/features/` | Features of the 160 full signals and the 1600 segments, and the spectra of Fig. 5 |
| `outputs/features_mean_removed/` | Same features, computed after the mean of the raw signal is removed |
| `outputs/tables/` | Results of the paper |
| `outputs/figures/` | Figures of the paper, and the same feature-space figures for the other test sessions |
| `outputs/peak_verification/` | Squared envelope spectrum of every recording with the selected peaks |
| `requirements.txt` | Python packages |
| `LICENSE` | Licence of the code |

## How to reproduce the results

The code requires Python 3.10 or later. The packages are installed using

```bash
pip install -r requirements.txt
```

The notebooks `02_analysis.ipynb` and `03_paper_figures.ipynb` can then be run in any order, because the features are included in `outputs/features/`. The raw recordings are only needed for `01_extract_features.ipynb` and are not part of this repository. Every analysis with random numbers has a fixed seed, so the results are the same as those in the paper each time the notebooks are run.

## Dataset

The dataset was recorded on the bearing test bench of the Centre for Asset Integrity Management at the University of Pretoria, using tapered roller bearings (Timken 32005X-90KB3). It contains recordings of a healthy bearing and of a bearing with a seeded outer-race fault. The nominal shaft speed was 2000 rpm, and each recording lasts 10 s and was sampled at 48 kHz.

Each bearing was tested in four test sessions ($T_1$ to $T_4$). A test session starts from a new assembly and consists of four cases, which were always applied in the same order. Five recordings ($R_1$ to $R_5$) were acquired for each case, which gives 80 recordings for each bearing.

| Case | Description | Folder of the raw recordings |
|---|---|---|
| $C_1$ | Reference case, recorded after the bearing was removed and refitted | `Baseline` |
| $C_2$ | Preload removed and refitted, without moving the bearing | `Visual` |
| $C_3$ | Preload and inner race removed and refitted | `No Outerrace` |
| $C_4$ | Preload and full bearing removed and refitted | `Outerrace` |

An assembly state is one case within one test session (e.g., $T_1C_2$), so each bearing has 16 assembly states. As the interventions were applied in a fixed order, $C_3$ and $C_4$ also include the effects of the earlier interventions.

The raw recordings are Excel files with the following folder structure, where the test sessions and the recordings are both numbered as `Test`. The $x$-axis signal is in the column `X - Axis`.

```
<folder of the raw recordings>/
    Healthy/  Test 1 ... Test 4/  Baseline, Visual, No Outerrace, Outerrace/  Test 1.xlsx ... Test 5.xlsx
    Damage/   Test 1 ... Test 4/  Baseline, Visual, No Outerrace, Outerrace/  Test 1.xlsx ... Test 5.xlsx
```

### Feature tables

Each row of a feature table is one observation, which is a full signal (10 s) or a segment (1 s).

| Column | Content |
|---|---|
| `bearing`, `test_session`, `case`, `recording`, `segment` | Position of the observation in the dataset |
| `A1`, `A2` | Amplitudes of the squared envelope spectrum at 1×BPFO and 2×BPFO, in (m/s²)² |
| `f1`, `f2` | Frequencies of the selected peaks, in Hz |
| `mean_square` | Mean square of the signal, in (m/s²)² |
| `mean_value` | Mean of the raw signal, in m/s² |

The features `A1` and `A2` are unnormalised. The normalised features are obtained by dividing them by `mean_square`, which removes the effect of the overall vibration level.

## Analysis parameters

The parameters are defined in the class `Config` of `uncertainty_core.py`.

| Parameter | Choice | Reason |
|---|---|---|
| Signal length | 10 s (full signal) and 1 s (segments) | Shows its effect on the results |
| Fast Fourier transform | $2^{22}$ points with zero-padding, no window | Error in the peak amplitudes below 1%, and narrowest peaks for a given signal length |
| Search bands | ±5 Hz around 276.27 Hz and 552.54 Hz | Allow for speed fluctuations and slip, and exclude the shaft harmonics |
| Significance level | 0.05 | Commonly used value |
| Permutation test | All 252 divisions of the recordings | All divisions can be evaluated (exact test) |
| Multiple testing | Benjamini-Hochberg procedure | The Bonferroni threshold cannot be reached |
| Bootstrap | 2000 resamples of whole recordings | Same outcome when the bootstrap is repeated |
| Margin ($\tau$) | 2 | The largest difference between the healthy assembly states should not reach the midpoint between the two bearings |

The recording is the unit of repetition in all the statistical tests, also for the segmented signals, because the segments of the same recording are not independent.

## Where to find each result

| Result in the paper | Notebook | File |
|---|---|---|
| Fig. 5 | 01 and 03 | `outputs/figures/peaks_*_T2_C1_R1_full.png` |
| Figs. 6 and 7 | 03 | `outputs/figures/fig_within_case_*_T2_*` |
| Fig. 8 | 03 | `outputs/figures/fig_heatmap_D_sigma_*` |
| Fig. 9 | 03 | `outputs/figures/fig_across_case_*_T2_*` |
| Fig. 10 | 03 | `outputs/figures/fig_heatmap_S_*` |
| Fig. 11 | 03 | `outputs/figures/fig_cluster_map_*` |
| Tables 3 and C.1 | 02 | `outputs/tables/variance_components.csv` |
| Table 4 | 02 | `outputs/tables/permutation_test.csv` |
| Table 5 | 02 | `outputs/tables/task_requirement.csv` |
| Table A.1 | 02 | `outputs/tables/indicators.csv` |
| Table B.1 | 02 | `outputs/tables/check_test_sessions.csv` |
| Table B.2 | 02 | `outputs/tables/check_synthetic_data.csv` |
| Other results of Appendix B | 02 | `outputs/tables/check_nested_model.csv`, `outputs/tables/check_normal_effects.csv` |
| Other values given in the text | 02 | `outputs/tables/values_in_text.csv` |

Figs. 1 to 4 are drawings and photographs, and Tables 1 and 2 list the bearing frequencies and the analysis parameters. They are not produced by the code.

## Citation

Please cite the paper if you use the code or the features.

```bibtex
@unpublished{Osetoba_DatasetLevelUncertainty,
  author = {Osetoba, Ayomide D. and Schmidt, Stephan and Wilke, Daniel N.},
  title  = {A Framework for Characterising Dataset-Level Uncertainty in Experimental
            Condition-Monitoring Datasets: A Rolling-Element Bearing Case Study},
  note   = {Submitted to the Journal of Dynamics, Monitoring and Diagnostics}
}
```

This entry will be updated with the year, volume and DOI after publication.

## Licence

The code is released under the MIT licence (see `LICENSE`).

## Contact

Ayomide D. Osetoba, Centre for Asset Integrity Management, Department of Mechanical and Aeronautical Engineering, University of Pretoria (ayomide.osetoba@tuks.co.za)
