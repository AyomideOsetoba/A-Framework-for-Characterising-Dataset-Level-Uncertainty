"""
Core code of the paper
"A Framework for Characterising Dataset-Level Uncertainty in Experimental Condition-Monitoring
Datasets: A Rolling-Element Bearing Case Study".

The code follows the four stages of the framework and uses the terms of the paper.

    Stage 1, Experimental design    Config, RawDataLoader
    Stage 2, Feature computation    SESProcessor, FeatureExtractor, FeatureTables
    Stage 3, Quantification         Indicators, VarianceComponents
    Stage 4, Assessment             StatisticalTests, TaskRequirement
    Appendices                      Intervals, AdditionalChecks, SyntheticData
    Figures and values              Figures, values_in_text

Terms
    bearing             health state of the target bearing (healthy or damaged)
    test session        T1 to T4, each starting from a new assembly
    case                C1 (reference case) and C2 to C4 (intervention cases)
    assembly state      one case within one test session, for example T1C2
    recording           R1 to R5, the unit of repetition in all the statistical tests
    signal              "full" (10 s recording) or "segmented" (ten segments of 1 s)
    observation         one full signal or one segment
    A1, A2              amplitudes of the squared envelope spectrum (SES) at 1xBPFO and 2xBPFO
    normalised          A1 and A2 divided by the mean square of the observation
"""

from __future__ import annotations

import itertools
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import fft
from scipy.signal import hilbert
from scipy.spatial import ConvexHull, QhullError

BEARINGS = ("healthy", "damaged")
TEST_SESSIONS = ("T1", "T2", "T3", "T4")
CASES = ("C1", "C2", "C3", "C4")
SIGNALS = ("full", "segmented")
FEATURES = ("A1", "A2")
VARIANTS = ("unnormalised", "normalised")

DESIGN = ["bearing", "test_session", "case", "recording"]


# =============================================================================
# Stage 1: Experimental design
# =============================================================================

@dataclass
class Config:
    """Experimental design and analysis parameters (Section 4 and Table 2 of the paper)."""

    # Folders
    data_root: Path = Path("data")
    output_dir: Path = Path("outputs")

    # Recordings
    sampling_hz: int = 48_000
    recording_s: float = 10.0
    n_recordings: int = 5
    channel_column: int = 2          # column of the x-axis accelerometer in the raw files
    channel_label: str = "X"         # expected in the header of this column
    first_data_row: int = 49         # first row with samples (counted from 0)
    bearing_folder: Dict[str, str] = field(default_factory=lambda: {"healthy": "Healthy", "damaged": "Damage"})
    case_folder: Dict[str, str] = field(default_factory=lambda: {
        "C1": "Baseline", "C2": "Visual", "C3": "No Outerrace", "C4": "Outerrace"})

    # Stage 2
    segment_s: float = 1.0
    n_fft: int = 2 ** 22             # error in the peak amplitudes below 1%
    bpfo_hz: float = 276.27          # at the nominal shaft speed of 2000 rpm
    half_band_hz: float = 5.0        # allows for speed fluctuations and slip, and excludes the shaft harmonics

    # Stage 4
    alpha: float = 0.05              # significance level
    n_bootstrap: int = 2000          # resamples of whole recordings
    margin: float = 2.0              # tau, smallest ratio accepted for the task
    n_permutations: int = 10_000     # random permutations of the F-tests (Appendix B)
    n_trials: int = 1000             # trials with synthetic data (Appendix B)
    seeds: Dict[str, int] = field(default_factory=lambda: {
        "intervals": 20_262_003,             # confidence intervals of D_Sigma and S
        "ratio, both features": 20_266_003,  # confidence interval of Delta / delta
        "ratio, one feature": 100,
        "permutations": 20_272_003})         # random permutations of the F-tests

    @property
    def n_samples(self) -> int:
        return int(round(self.sampling_hz * self.recording_s))

    @property
    def segment_samples(self) -> int:
        return int(round(self.sampling_hz * self.segment_s))

    @property
    def n_segments(self) -> int:
        return self.n_samples // self.segment_samples

    @property
    def bin_hz(self) -> float:
        """Spacing of the frequency bins."""
        return self.sampling_hz / self.n_fft

    @property
    def target_hz(self) -> Tuple[float, float]:
        """Theoretical frequencies of 1xBPFO and 2xBPFO."""
        return self.bpfo_hz, 2 * self.bpfo_hz

    def rng(self, analysis: str, k: int = 0) -> np.random.Generator:
        """Random numbers with a fixed seed for each analysis, so that every result can be repeated."""
        return np.random.default_rng(self.seeds[analysis] + k)

    def folder(self, name: str) -> Path:
        path = Path(self.output_dir) / name
        path.mkdir(parents=True, exist_ok=True)
        return path


class RawDataLoader:
    """Reads the x-axis signal of one recording from the raw Excel files.

    Folder layout: <data_root>/<Healthy or Damage>/Test <test session>/<case folder>/Test <recording>.xlsx
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        try:
            import python_calamine  # noqa: F401  (faster than openpyxl)
            self.engine = "calamine"
        except ImportError:
            self.engine = "openpyxl"

    def recordings(self) -> List[Tuple[str, str, str, int]]:
        """All combinations of bearing, test session, case and recording."""
        return list(itertools.product(BEARINGS, TEST_SESSIONS, CASES, range(1, self.cfg.n_recordings + 1)))

    def path(self, bearing: str, test_session: str, case: str, recording: int) -> Path:
        folder = (Path(self.cfg.data_root) / self.cfg.bearing_folder[bearing]
                  / f"Test {test_session[1:]}" / self.cfg.case_folder[case])
        for file in sorted(folder.glob("*")):
            if file.stem == f"Test {recording}" and file.suffix.lower() == ".xlsx":
                return file
        raise FileNotFoundError(f"No file for {bearing} {test_session}{case}R{recording} in {folder}")

    def missing(self) -> List[str]:
        """Recordings without a raw file."""
        out = []
        for key in self.recordings():
            try:
                self.path(*key)
            except FileNotFoundError as error:
                out.append(str(error))
        return out

    def load(self, bearing: str, test_session: str, case: str, recording: int) -> np.ndarray:
        path = self.path(bearing, test_session, case, recording)
        sheet = pd.read_excel(path, header=None, usecols=[self.cfg.channel_column], engine=self.engine)
        header = str(sheet.iloc[1, 0])
        if not re.search(rf"(?<![A-Za-z]){re.escape(self.cfg.channel_label)}", header):
            raise ValueError(f"{path}: the header '{header}' does not contain '{self.cfg.channel_label}'")
        signal = pd.to_numeric(sheet.iloc[self.cfg.first_data_row:, 0], errors="coerce").to_numpy(dtype=float)
        signal = signal[:self.cfg.n_samples]
        if signal.size < self.cfg.n_samples or not np.all(np.isfinite(signal)):
            raise ValueError(f"{path}: fewer than {self.cfg.n_samples} valid samples")
        return signal


# =============================================================================
# Stage 2: Feature computation
# =============================================================================

class SESProcessor:
    """Squared envelope spectrum (SES) of one observation and its peaks at 1xBPFO and 2xBPFO.

    SES(f) = (2 / N) |FFT(e(t) - mean of e(t))|, where e(t) is the squared magnitude of the analytic
    signal and N is the number of samples of the observation.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.frequency = np.arange(cfg.n_fft // 2) * cfg.bin_hz
        self.bands = [np.flatnonzero(np.abs(self.frequency - f) <= cfg.half_band_hz) for f in cfg.target_hz]

    def spectrum(self, x: np.ndarray) -> np.ndarray:
        """One-sided SES. The mean of the raw signal is not removed (Table 2 of the paper)."""
        if len(x) > self.cfg.n_fft:
            raise ValueError("The FFT has fewer points than the signal, which would shorten the signal")
        envelope = np.abs(hilbert(x)) ** 2
        return 2 * np.abs(fft(envelope - envelope.mean(), self.cfg.n_fft))[:self.cfg.n_fft // 2] / len(x)

    def features(self, x: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
        """A1 and A2 (largest SES value in each search band), their frequencies, and the mean square and
        mean value of the observation. The SES is returned as well."""
        ses = self.spectrum(x)
        peaks = [band[np.argmax(ses[band])] for band in self.bands]
        row = {f"A{h}": float(ses[k]) for h, k in enumerate(peaks, 1)}
        row.update({f"f{h}": float(self.frequency[k]) for h, k in enumerate(peaks, 1)})
        row.update(mean_square=float(np.mean(x ** 2)), mean_value=float(np.mean(x)))
        return row, ses


class FeatureExtractor:
    """Features of the full signal and of the ten segments of every recording."""

    def __init__(self, cfg: Config, remove_mean: bool = False):
        self.cfg = cfg
        self.remove_mean = remove_mean    # True only for the check of the mean of the raw signal (Section 5.2.1)
        self.loader = RawDataLoader(cfg)
        self.processor = SESProcessor(cfg)

    def recording(self, key: Tuple[str, str, str, int], figure_dir: Optional[Path] = None):
        """Feature rows of one recording (one full signal and ten segments)."""
        x = self.loader.load(*key)
        length = self.cfg.segment_samples
        observations = [x] + [x[k * length:(k + 1) * length] for k in range(self.cfg.n_segments)]
        rows = []
        for k, obs in enumerate(observations):
            row, ses = self.processor.features(obs - obs.mean() if self.remove_mean else obs)
            rows.append({**dict(zip(DESIGN, key)), **({"segment": k} if k else {}), **row})
            if figure_dir is not None and k <= 1:
                part = "segment01" if k else "full"
                Figures(self.cfg).peaks(self.processor.frequency, ses, row,
                                        Path(figure_dir) / f"peaks_{'_'.join(key[:3])}_R{key[3]}_{part}.png")
        return rows[0], rows[1:]

    def all_recordings(self, n_jobs: int = 1, figure_dir: Optional[Path] = None) -> "FeatureTables":
        keys, results, start = self.loader.recordings(), [], time.time()

        def progress():
            if len(results) % 20 == 0:
                print(f"{len(results)} of {len(keys)} recordings ({(time.time() - start) / 60:.1f} min)", flush=True)

        if n_jobs == 1:
            for key in keys:
                results.append(self.recording(key, figure_dir))
                progress()
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                jobs = [pool.submit(_recording_worker, self.cfg, self.remove_mean, key, figure_dir) for key in keys]
                for job in as_completed(jobs):
                    results.append(job.result())
                    progress()
        full = pd.DataFrame([r[0] for r in results]).sort_values(DESIGN)
        segmented = pd.DataFrame([row for r in results for row in r[1]]).sort_values(DESIGN + ["segment"])
        return FeatureTables(full.reset_index(drop=True), segmented.reset_index(drop=True))


def _recording_worker(cfg, remove_mean, key, figure_dir):
    import matplotlib
    matplotlib.use("Agg")
    return FeatureExtractor(cfg, remove_mean).recording(key, figure_dir)


class FeatureTables:
    """Feature tables of the full and the segmented signals."""

    FILES = {"full": "features_full.csv", "segmented": "features_segmented.csv"}

    def __init__(self, full: pd.DataFrame, segmented: pd.DataFrame):
        self.tables = {"full": full, "segmented": segmented}

    @classmethod
    def load(cls, folder: Path) -> "FeatureTables":
        return cls(*(pd.read_csv(Path(folder) / cls.FILES[s]) for s in SIGNALS))

    def save(self, folder: Path) -> None:
        for s in SIGNALS:
            self.tables[s].to_csv(Path(folder) / self.FILES[s], index=False, float_format="%.10e")

    def normalised(self) -> "FeatureTables":
        """A1 and A2 divided by the mean square of the same observation."""
        return FeatureTables(*(t.assign(**{f: t[f] / t["mean_square"] for f in FEATURES})
                               for t in self.tables.values()))

    def variant(self, name: str) -> "FeatureTables":
        return self if name == "unnormalised" else self.normalised()

    def array(self, bearing: str, signal: str, columns: Sequence[str] = FEATURES) -> np.ndarray:
        """Values with the dimensions test session, case, recording, observation and column."""
        t = self.tables[signal]
        t = t[t.bearing == bearing].sort_values(DESIGN[1:] + (["segment"] if signal == "segmented" else []))
        return t[list(columns)].to_numpy(dtype=float).reshape(
            len(TEST_SESSIONS), len(CASES), t.recording.nunique(), -1, len(columns))


# =============================================================================
# Stage 3: Quantification
# =============================================================================

class Indicators:
    """Multivariate indicators of a set of observations (rows) in the feature space (Section 3.3.1)."""

    @staticmethod
    def covariance_dispersion(points: np.ndarray) -> np.ndarray:
        """D_Sigma = det(covariance matrix)^(1 / (2d)). The observations are in the last two dimensions."""
        centred = points - points.mean(axis=-2, keepdims=True)
        covariance = np.swapaxes(centred, -1, -2) @ centred / (points.shape[-2] - 1)
        return np.maximum(np.linalg.det(covariance), 0.0) ** (1 / (2 * points.shape[-1]))

    @staticmethod
    def hull(points: np.ndarray) -> Optional[ConvexHull]:
        try:
            return ConvexHull(points)
        except QhullError:      # fewer than three different observations, or all of them on one line
            return None

    @classmethod
    def hull_dispersion(cls, points: np.ndarray) -> float:
        """D_hull = sqrt(area of the convex hull), with all the observations."""
        hull = cls.hull(points)
        return float(np.sqrt(hull.volume)) if hull is not None else np.nan    # .volume is the area in 2D

    @staticmethod
    def table(features: FeatureTables) -> pd.DataFrame:
        """D_Sigma, D_hull and S of every assembly state. S is relative to C1 of the same test session."""
        rows = []
        for signal, bearing in itertools.product(SIGNALS, BEARINGS):
            x = features.array(bearing, signal)
            points = x.reshape(*x.shape[:2], -1, 2)
            centroid = points.mean(axis=2)
            for (i, t), (j, c) in itertools.product(enumerate(TEST_SESSIONS), enumerate(CASES)):
                rows.append(dict(
                    signal=signal, bearing=bearing, test_session=t, case=c, n_observations=points.shape[2],
                    centroid_A1=centroid[i, j, 0], centroid_A2=centroid[i, j, 1],
                    D_Sigma=float(Indicators.covariance_dispersion(points[i, j])),
                    D_hull=Indicators.hull_dispersion(points[i, j]),
                    S=float(np.linalg.norm(centroid[i, j] - centroid[i, 0])) if j else np.nan))
        return pd.DataFrame(rows)


class VarianceComponents:
    """Univariate indicators from the fully nested model (Section 3.3.2).

    The third, second and first levels of variability are the test sessions, the assembly states and the
    recordings. For the segmented signals, the segments are an additional level below the recordings.
    """

    @staticmethod
    def mean_squares(y: np.ndarray) -> List[float]:
        """Mean squares of the balanced nested design, from the test sessions downwards."""
        means = [y]
        for _ in range(y.ndim - 1):
            means.insert(0, means[0].mean(axis=-1))
        out = []
        for k, mean in enumerate(means):
            parent = y.mean() if k == 0 else means[k - 1][..., None]
            repeats = math.prod(y.shape[k + 1:])
            out.append(repeats * np.sum((mean - parent) ** 2) / (math.prod(y.shape[:k]) * (y.shape[k] - 1)))
        return out

    @classmethod
    def estimate(cls, y: np.ndarray) -> Dict[str, float]:
        """s_r, s_I and the intraclass correlation coefficients of one feature.

        y has the dimensions test session, case, recording and (for the segmented signals) segment.
        Negative variance estimates are set to zero.
        """
        ms = cls.mean_squares(y)
        variance = [max((ms[k] - ms[k + 1]) / math.prod(y.shape[k + 1:]), 0.0) for k in range(len(ms) - 1)] + [ms[-1]]
        within, total = sum(variance[2:]), sum(variance)
        between_sd = math.sqrt(variance[0] + variance[1])
        return dict(mean=y.mean(), s_r=math.sqrt(within), s_I=math.sqrt(total), s_I_over_s_r=math.sqrt(total / within),
                    ICC_C=variance[1] / total, ICC_T=variance[0] / total,
                    between_assembly_percent=100 * between_sd / y.mean(),
                    shared_variance=variance[2] / within)    # shared by the segments of a recording

    @classmethod
    def table(cls, features: FeatureTables) -> pd.DataFrame:
        """Variance components with the adjusted p-values of both F-tests (Tables 3 and C.1)."""
        rows = []
        for signal, bearing, (k, feature) in itertools.product(SIGNALS, BEARINGS, enumerate(FEATURES)):
            y = features.array(bearing, signal)[..., k]
            y = y[..., 0] if signal == "full" else y
            row = cls.estimate(y)
            if signal == "full":
                row["shared_variance"] = np.nan
            rows.append(dict(signal=signal, bearing=bearing, feature=feature, **row, **StatisticalTests.f_tests(y)))
        return StatisticalTests.adjust(pd.DataFrame(rows), ("p_C", "p_T"))


# =============================================================================
# Stage 4: Assessment
# =============================================================================

class StatisticalTests:
    """Two F-tests and one permutation test (Section 3.4.1). The recording is the unit of repetition."""

    @staticmethod
    def benjamini_hochberg(p: Sequence[float], any_dependence: bool = False) -> np.ndarray:
        """Adjusted p-values. With any_dependence, the Benjamini-Yekutieli procedure is used."""
        p = np.asarray(p, dtype=float)
        order = np.argsort(p)
        factor = np.sum(1 / np.arange(1, p.size + 1)) if any_dependence else 1.0
        scaled = factor * p[order] * p.size / np.arange(1, p.size + 1)
        adjusted = np.empty(p.size)
        adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
        return adjusted

    @classmethod
    def adjust(cls, table: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
        """Adjustment for multiple testing, separately for each test and signal length."""
        for c in columns:
            table[f"{c}_adjusted"] = table.groupby("signal")[c].transform(lambda p: cls.benjamini_hochberg(p))
        return table

    @staticmethod
    def f_tests(y: np.ndarray) -> Dict[str, float]:
        """First F-test (assembly states against recordings) and second F-test (test sessions against
        assembly states). The segments are first averaged within each recording."""
        y = y.mean(axis=3) if y.ndim == 4 else y
        ms_t, ms_c, ms_r = VarianceComponents.mean_squares(y)
        n_t, n_c, n_r = y.shape
        df_t, df_c, df_r = n_t - 1, n_t * (n_c - 1), n_t * n_c * (n_r - 1)
        f_c, f_t = ms_c / ms_r, ms_t / ms_c
        return dict(F_C=f_c, F_T=f_t, p_C=stats.f.sf(f_c, df_c, df_r), p_T=stats.f.sf(f_t, df_t, df_c))

    @staticmethod
    def divisions(n: int) -> np.ndarray:
        """All divisions of 2n recordings into two groups of n (1 marks the first group)."""
        out = np.zeros((math.comb(2 * n, n), 2 * n))
        for row, group in zip(out, itertools.combinations(range(2 * n), n)):
            row[list(group)] = 1
        return out

    @classmethod
    def permutation_test(cls, reference: np.ndarray, intervention: np.ndarray,
                         divisions: Optional[np.ndarray] = None) -> float:
        """p-value of the centroid shift. Both arguments hold one row for each recording, which is the mean
        of its observations. Every division of the recordings is used unless divisions are given."""
        n = len(reference)
        recordings = np.vstack([intervention, reference])
        divisions = cls.divisions(n) if divisions is None else divisions
        shift = np.linalg.norm((2 * divisions - 1) @ recordings / n, axis=1)
        observed = np.linalg.norm(intervention.mean(axis=0) - reference.mean(axis=0))
        return float(np.mean(shift >= observed * (1 - 1e-12)))

    @classmethod
    def permutation_table(cls, features: FeatureTables) -> pd.DataFrame:
        """Permutation test of all the centroid shifts (Table 4). The adjustment with the
        Benjamini-Yekutieli procedure is described in Appendix B."""
        rows, divisions = [], None
        for signal, bearing in itertools.product(SIGNALS, BEARINGS):
            x = features.array(bearing, signal).mean(axis=3)
            divisions = cls.divisions(x.shape[2]) if divisions is None else divisions
            for (i, t), j in itertools.product(enumerate(TEST_SESSIONS), range(1, len(CASES))):
                rows.append(dict(signal=signal, bearing=bearing, test_session=t, case=CASES[j],
                                 S=np.linalg.norm(x[i, j].mean(axis=0) - x[i, 0].mean(axis=0)),
                                 p=cls.permutation_test(x[i, 0], x[i, j], divisions)))
        table = cls.adjust(pd.DataFrame(rows), ("p",))
        table["p_adjusted_any_dependence"] = table.groupby("signal")["p"].transform(
            lambda p: cls.benjamini_hochberg(p, any_dependence=True))
        return table


class TaskRequirement:
    """Task requirement for fault detection (Sections 3.4.2 and 5.3).

    Delta is the smallest distance between a healthy and a damaged centroid, and delta is the largest
    distance between two centroids of the same bearing. The 95% confidence interval of the ratio
    Delta / delta_healthy is compared with one and with the margin tau.
    """

    FEATURE_SETS = {"A1 and A2": [0, 1], "A1": [0], "A2": [1]}

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @staticmethod
    def distances(healthy: np.ndarray, damaged: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Delta, delta_healthy and delta_damaged. The centroids are in the last two dimensions."""
        def distance(a, b):
            return np.linalg.norm(a[..., :, None, :] - b[..., None, :, :], axis=-1)
        return (distance(healthy, damaged).min(axis=(-1, -2)), distance(healthy, healthy).max(axis=(-1, -2)),
                distance(damaged, damaged).max(axis=(-1, -2)))

    def outcome(self, low: float, high: float) -> str:
        return "negligible" if low > self.cfg.margin else "influential" if high < 1 else "ambiguous"

    def table(self, features: FeatureTables, variant: str) -> pd.DataFrame:
        """Ratio, 95% confidence interval and outcome for both features together and for each feature (Table 5)."""
        rows = []
        for k, signal in enumerate(SIGNALS):
            # one mean for each recording, with the dimensions bearing, assembly state, recording and feature
            x = np.stack([features.array(b, signal).mean(axis=3).reshape(-1, self.cfg.n_recordings, 2) for b in BEARINGS])
            for name, columns in self.FEATURE_SETS.items():
                rng = self.cfg.rng("ratio, both features", k) if len(columns) == 2 else self.cfg.rng("ratio, one feature")
                pick = rng.integers(0, x.shape[2], (self.cfg.n_bootstrap, *x.shape[:3]))
                resampled = np.take_along_axis(x[None], pick[..., None], axis=3).mean(axis=3)
                separation, healthy, damaged = self.distances(*x.mean(axis=2)[:, :, columns])
                r_separation, r_healthy, _ = self.distances(resampled[:, 0][..., columns], resampled[:, 1][..., columns])
                low, high = np.quantile(r_separation / r_healthy, [0.025, 0.975])
                rows.append(dict(variant=variant, signal=signal, features=name, Delta=separation, delta_healthy=healthy,
                                 delta_damaged=damaged, ratio=separation / healthy, low=low, high=high,
                                 outcome=self.outcome(low, high)))
        return pd.DataFrame(rows)


# =============================================================================
# Appendices
# =============================================================================

class Intervals:
    """95% confidence intervals of D_Sigma and S (Appendix A), from the bootstrap of whole recordings."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def table(self, features: FeatureTables) -> pd.DataFrame:
        table = Indicators.table(features)
        n = self.cfg.n_recordings
        for k, row in table.iterrows():
            x = features.array(row.bearing, row.signal)[TEST_SESSIONS.index(row.test_session)]
            case, reference = x[CASES.index(row.case)], x[0]
            pick = self.cfg.rng("intervals", k).integers(0, n, (self.cfg.n_bootstrap, 2, n))
            points = case[pick[:, 0]].reshape(self.cfg.n_bootstrap, -1, 2)
            dispersion = Indicators.covariance_dispersion(points)
            if row.signal == "full":    # two different recordings are not sufficient for a covariance matrix
                dispersion = dispersion[[len(set(p)) >= 3 for p in pick[:, 0]]]
            table.loc[k, ["D_Sigma_low", "D_Sigma_high"]] = np.quantile(dispersion, [0.025, 0.975])
            table.loc[k, "D_Sigma_resamples_used"] = len(dispersion)
            if row.case != "C1":
                shift = np.linalg.norm(points.mean(axis=1) - reference[pick[:, 1]].mean(axis=(1, 2)), axis=1)
                table.loc[k, ["S_low", "S_high"]] = np.quantile(shift, [0.025, 0.975])
        return table

    @staticmethod
    def dispersion_ranking(indicators: pd.DataFrame) -> pd.DataFrame:
        """Spearman rank correlation coefficient between D_Sigma and D_hull of the 16 assembly states."""
        return pd.DataFrame([dict(signal=s, bearing=b, coefficient=stats.spearmanr(g.D_Sigma, g.D_hull)[0])
                             for (s, b), g in indicators.groupby(["signal", "bearing"])])


class AdditionalChecks:
    """Checks of the number of test sessions, the nested model and the normally distributed effects (Appendix B)."""

    def __init__(self, cfg: Config, features: FeatureTables):
        self.cfg = cfg
        self.features = features

    def _feature_arrays(self):
        """One array (test session, case, recording, segment) for each signal length, bearing and feature."""
        for signal, bearing, (k, feature) in itertools.product(SIGNALS, BEARINGS, enumerate(FEATURES)):
            y = self.features.array(bearing, signal)[..., k]
            yield dict(signal=signal, bearing=bearing, feature=feature), y[..., 0] if signal == "full" else y

    def number_of_test_sessions(self) -> pd.DataFrame:
        """Variance components and F-tests with one test session left out at a time."""
        out = []
        for left_out in (None, *TEST_SESSIONS):
            keep = [i for i, t in enumerate(TEST_SESSIONS) if t != left_out]
            rows = []
            for key, y in self._feature_arrays():
                estimate = VarianceComponents.estimate(y[keep])
                rows.append(dict(left_out=left_out or "none", **key,
                                 **{k: estimate[k] for k in ("s_I_over_s_r", "ICC_C", "ICC_T")},
                                 **StatisticalTests.f_tests(y[keep])))
            out.append(StatisticalTests.adjust(pd.DataFrame(rows), ("p_C", "p_T")))
        return pd.concat(out, ignore_index=True)

    def nested_model(self) -> pd.DataFrame:
        """Effect of the cases that is common to all the test sessions, tested against its interaction with
        the test sessions."""
        rows = []
        for key, y in self._feature_arrays():
            m = y.reshape(*y.shape[:2], -1).mean(axis=2)      # mean of each assembly state
            n_t, n_c = m.shape
            case_effect = m.mean(axis=0) - m.mean()
            interaction = m - m.mean(axis=1, keepdims=True) - m.mean(axis=0) + m.mean()
            df = n_c - 1, (n_t - 1) * (n_c - 1)
            f = (n_t * np.sum(case_effect ** 2) / df[0]) / (np.sum(interaction ** 2) / df[1])
            rows.append(dict(**key, F=f, df_cases=df[0], df_interaction=df[1], p=stats.f.sf(f, *df)))
        return pd.DataFrame(rows)

    def normally_distributed_effects(self) -> pd.DataFrame:
        """p-values of the F-tests from random permutations and with the logarithm of the features."""
        rows, n = [], self.cfg.n_permutations
        for k, (key, y) in enumerate(self._feature_arrays()):
            y_log = np.log(y)
            y = y.mean(axis=3) if y.ndim == 4 else y
            n_t, n_c, n_r = y.shape
            observed, rng = StatisticalTests.f_tests(y), self.cfg.rng("permutations", k)
            count = dict(p_C=1, p_T=1)      # the observed arrangement is counted as one of the permutations
            for _ in range(n):              # recordings among the assembly states of the same test session
                order = np.argsort(rng.random((n_t, n_c * n_r)), axis=1)
                z = np.take_along_axis(y.reshape(n_t, -1), order, axis=1).reshape(y.shape)
                count["p_C"] += StatisticalTests.f_tests(z)["F_C"] >= observed["F_C"]
            for _ in range(n):              # assembly states among the test sessions
                z = y.reshape(-1, n_r)[rng.permutation(n_t * n_c)].reshape(y.shape)
                count["p_T"] += StatisticalTests.f_tests(z)["F_T"] >= observed["F_T"]
            logarithm = StatisticalTests.f_tests(y_log)
            rows.append(dict(**key, **{p: observed[p] for p in count},
                             **{f"{p}_permutation": c / (n + 1) for p, c in count.items()},
                             **{f"{p}_logarithm": logarithm[p] for p in count}))
        columns = [f"{p}{kind}" for kind in ("", "_permutation", "_logarithm") for p in ("p_C", "p_T")]
        return StatisticalTests.adjust(pd.DataFrame(rows), columns)


class SyntheticData:
    """Check of the number of recordings per case (Appendix B, Table B.2).

    The synthetic data are random values with a known centroid shift. They do not represent a vibration
    signal or a fault. The standard deviation of both features (s_r) is one, so that the centroid shift is
    expressed in units of s_r. If a recording has ten segments, they share a part of their variance.
    """

    # recordings per case, observations per recording, shared variance, seed, centroid shifts
    SETTINGS = (
        (5, 1, None, 20_270_008, (0, 0.25, 0.5, 1, 1.5, 2, 3)),
        (10, 1, None, 20_270_753, (0,)),
        (10, 1, None, 20_270_705, (1, 1.5, 2)),
        (5, 10, 0.0, 20_270_503, (0, 0.25, 0.5, 1, 1.5, 2, 3)),
        (5, 10, 0.1, 20_270_504, (0, 0.25, 0.5, 1, 1.5, 2, 3)),
        (5, 10, 0.3, 20_270_505, (0, 0.25, 0.5, 1, 1.5, 2, 3)),
        (5, 10, 0.6, 20_270_506, (0, 0.25, 0.5, 1, 1.5, 2, 3)),
    )

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @staticmethod
    def _case(rng: np.random.Generator, n_recordings: int, n_observations: int, shared: Optional[float]) -> np.ndarray:
        """Mean of the observations of each recording, for one case."""
        if shared is None:
            return rng.normal(size=(n_recordings, 2))
        recording = rng.normal(0, math.sqrt(shared), (n_recordings, 1, 2))
        segments = rng.normal(0, math.sqrt(1 - shared), (n_recordings, n_observations, 2))
        return (recording + segments).mean(axis=1)

    @staticmethod
    def _random_divisions(rng: np.random.Generator, n: int, n_divisions: int = 999) -> np.ndarray:
        """Random divisions for more than five recordings, together with the observed division."""
        out = np.zeros((n_divisions + 1, 2 * n))
        out[0, :n] = 1
        np.put_along_axis(out[1:], np.argsort(rng.random((n_divisions, 2 * n)), axis=1)[:, :n], 1, axis=1)
        return out

    def table(self) -> pd.DataFrame:
        rows, exact = [], StatisticalTests.divisions(5)
        for n, n_obs, shared, seed, shifts in self.SETTINGS:
            rng = np.random.default_rng(seed)
            for shift in shifts:
                detected = 0
                for _ in range(self.cfg.n_trials):
                    reference = self._case(rng, n, n_obs, shared)
                    intervention = self._case(rng, n, n_obs, shared) + np.array([shift, 0])
                    divisions = exact if n == 5 else self._random_divisions(rng, n)
                    detected += StatisticalTests.permutation_test(reference, intervention, divisions) < self.cfg.alpha
                rows.append(dict(recordings_per_case=n, observations_per_recording=n_obs, shared_variance=shared,
                                 centroid_shift_in_s_r=shift, percentage_below_alpha=100 * detected / self.cfg.n_trials))
        table = pd.DataFrame(rows)
        table["order"] = table.observations_per_recording * 100 + table.recordings_per_case
        return table.sort_values(["order", "shared_variance", "centroid_shift_in_s_r"]).drop(columns="order").reset_index(drop=True)


# =============================================================================
# Values given in the text of the paper
# =============================================================================

def values_in_text(cfg: Config, features: FeatureTables, without_mean: Optional[FeatureTables] = None) -> pd.DataFrame:
    """Values of Sections 4 and 5 and of the appendices that are not in a table or figure of the paper."""
    rows = []

    def add(section, description, value, unit=""):
        rows.append(dict(section=section, description=description, value=value, unit=unit))

    full, segmented = (features.tables[s] for s in SIGNALS)
    x = {(s, b): features.array(b, s) for s in SIGNALS for b in BEARINGS}
    centroids = {k: v.mean(axis=(2, 3)) for k, v in x.items()}

    # 4.2 and 4.4
    f1 = full[full.bearing == "damaged"].f1
    add("4.2", "Mean 1xBPFO frequency of the damaged bearing below its theoretical value", cfg.bpfo_hz - f1.mean(), "Hz")
    add("4.2", "Same difference", 100 * (1 - f1.mean() / cfg.bpfo_hz), "%")
    add("4.2", "Standard deviation of this frequency over all the recordings", 100 * f1.std() / f1.mean(), "%")
    add("4.4", "Spacing of the frequency bins", cfg.bin_hz, "Hz")
    for b, s in itertools.product(reversed(BEARINGS), SIGNALS):
        t = features.tables[s][features.tables[s].bearing == b]
        add("4.4", f"Second harmonic within 0.5 Hz of twice the first, {b} bearing, {s} signals",
            100 * np.mean((t.f2 - 2 * t.f1).abs() < 0.5), "%")
    add("4.6", "Largest mean of the raw signal relative to its RMS value",
        max(100 * (t.mean_value.abs() / np.sqrt(t.mean_square)).max() for t in (full, segmented)), "%")

    # 5.1
    means = x["segmented", "damaged"][1, 0].mean(axis=1)[:, 0]
    add("5.1", "Smallest recording mean of A1, damaged bearing, T2C1, segmented signals", means.min() * 1e3, "10^-3")
    add("5.1", "Largest recording mean of A1, damaged bearing, T2C1, segmented signals", means.max() * 1e3, "10^-3")
    for (s, b), g in Indicators.table(features).groupby(["signal", "bearing"]):
        add("5.1", f"Largest D_Sigma divided by the smallest, {b} bearing, {s} signals", g.D_Sigma.max() / g.D_Sigma.min())

    # 5.2
    if without_mean is not None:
        t = VarianceComponents.table(without_mean).set_index(["signal", "bearing", "feature"])
        add("5.2.1", "p_C of A1, healthy bearing, full signals, mean of the raw signal removed",
            t.loc[("full", "healthy", "A1"), "p_C_adjusted"])
    session_mean = x["full", "damaged"][..., 1].mean(axis=(1, 2, 3))
    add("5.2.1", "Mean A2 in T1 divided by the largest mean of the other test sessions, damaged bearing, full signals",
        session_mean[0] / session_mean[1:].max())
    t = full[full.bearing == "damaged"]
    for session, ratio in (t.A2 / t.A1).groupby(t.test_session).median().items():
        add("5.2.1", f"Median A2/A1, damaged bearing, {session}, full signals", ratio)
    power = pd.DataFrame([dict(signal="full", bearing=b, **StatisticalTests.f_tests(
        features.array(b, "full", ("mean_square",))[..., 0, 0])) for b in BEARINGS])
    for r in power.itertuples():
        add("5.2.3", f"First F-test of the mean square, {r.bearing} bearing (before the adjustment)", r.p_C)
        add("5.2.3", f"Second F-test of the mean square, {r.bearing} bearing (before the adjustment)", r.p_T)
    square = np.stack([features.array(b, "full", ("mean_square",)).mean(axis=(2, 3, 4)) for b in BEARINGS])
    change = 100 * (square[..., 1:] / square[..., :1] - 1)
    add("Appendix C", "Smallest change of the mean square relative to the reference case", change.min(), "%")
    add("Appendix C", "Largest change of the mean square relative to the reference case", change.max(), "%")

    # 5.3
    for s, b in itertools.product(SIGNALS, BEARINGS):
        a1 = centroids[s, b][..., 0] * 1e3
        add("5.3", f"Smallest centroid A1, {b} bearing, {s} signals", a1.min(), "10^-3")
        add("5.3", f"Largest centroid A1, {b} bearing, {s} signals", a1.max(), "10^-3")
    limit = segmented[segmented.bearing == "healthy"].A2.max()
    add("5.3", "Segments of the damaged bearing with A2 within the range of the healthy bearing",
        int((segmented[segmented.bearing == "damaged"].A2 <= limit).sum()), "of 800")
    add("5.3", "Damaged observations with A1 within the range of the healthy bearing",
        int(sum((t[t.bearing == "damaged"].A1 <= t[t.bearing == "healthy"].A1.max()).sum() for t in (full, segmented))))
    add("5.3", "Mean square of the damaged bearing divided by that of the healthy bearing", square[1].mean() / square[0].mean())
    for s in SIGNALS:
        h, d = (centroids[s, b].reshape(-1, 2) for b in BEARINGS)
        separation, _, damaged = TaskRequirement.distances(h, d)
        i, j = np.unravel_index(np.argmax(np.linalg.norm(d[:, None] - d[None], axis=2)), (16, 16))
        names = [t + c for t in TEST_SESSIONS for c in CASES]
        add("5.3", f"delta_damaged, {s} signals (between {names[i]} and {names[j]})", damaged * 1e4, "10^-4")
        add("5.3", f"Twice delta_damaged divided by Delta, {s} signals", cfg.margin * damaged / separation)
    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================

class Figures:
    """Figs. 5 to 11 of the paper. Each panel is saved separately, and the captions are in the paper."""

    COLOURS = ("blue", "black", "green", "red", "purple")
    MARKERS = ("o", "s", "^", "*", "P")
    BEARING_COLOUR = {"healthy": "blue", "damaged": "red"}
    AXES = [0.125, 0.135, 0.85, 0.79]       # same frame in all the feature-space figures

    def __init__(self, cfg: Config):
        import matplotlib
        self.cfg = cfg
        matplotlib.rcParams.update({
            "font.family": "serif", "font.serif": ["Times New Roman", "TeX Gyre Termes", "STIXGeneral"],
            "mathtext.fontset": "stix", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
            "axes.labelsize": 16, "axes.titlesize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
            "legend.fontsize": 12, "savefig.dpi": 300, "savefig.bbox": "tight"})

    @staticmethod
    def _label(name: str) -> str:
        """T1 or C1 with a subscript, as in the paper."""
        return f"${name[0]}_{name[1:]}$"

    @staticmethod
    def _save(fig, path: Path, pdf: bool, same_size: bool = True, dpi: int = 300) -> None:
        """same_size keeps the full canvas, so that the panels of a figure have the same size."""
        import matplotlib.pyplot as plt
        with plt.rc_context({"savefig.bbox": "standard" if same_size else "tight", "savefig.dpi": dpi}):
            fig.savefig(Path(path).with_suffix(".png"))
            if pdf:
                fig.savefig(Path(path).with_suffix(".pdf"))
        plt.close(fig)

    @staticmethod
    def _powers(axis) -> None:
        """Tick labels in units of 10^-3."""
        from matplotlib.ticker import ScalarFormatter
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-3, -3))
        axis.set_major_formatter(formatter)

    # ----- Fig. 5 ------------------------------------------------------------
    def peaks(self, frequency: np.ndarray, ses: np.ndarray, row: Dict[str, float], path: Path,
              largest_hz: float = 1000.0, half_width_hz: float = 15.0) -> None:
        """SES up to 1 kHz (top) and around 1xBPFO and 2xBPFO (bottom), with the search bands and the peaks."""
        import matplotlib.pyplot as plt

        def draw(ax, low, high, width):
            shown = (frequency >= low) & (frequency <= high)
            ax.plot(frequency[shown], ses[shown], color="black", lw=width)
            top = 1.18 * ses[shown & (frequency >= 2.0)].max()    # without the values close to 0 Hz
            ax.set(xlim=(low, high), ylim=(0, top))
            ax.set_xlabel("Frequency [Hz]", fontsize=14, labelpad=2)
            ax.set_ylabel("Amplitude", fontsize=14)
            ax.yaxis.set_label_coords(-0.42 / (7.2 * ax.get_position().width), 0.5)
            ax.tick_params(labelsize=12)
            self._powers(ax.yaxis)
            ax.yaxis.get_offset_text().set_fontsize(12)
            ax.locator_params(axis="y", nbins=6)
            return top

        fig = plt.figure(figsize=(7.2, 5.2))
        ax = fig.add_axes([0.100, 0.600, 0.865, 0.350])
        top = draw(ax, 0.0, largest_hz, 0.5)
        for h in (1, 2):
            ax.scatter(row[f"f{h}"], row[f"A{h}"], color="red", s=30, zorder=3)
            ax.text(row[f"f{h}"] + 10, row[f"A{h}"] + 0.03 * top, rf"${h}\times$BPFO", color="red", fontsize=13)
        for h, target in enumerate(self.cfg.target_hz, 1):
            ax = fig.add_axes([0.100 if h == 1 else 0.590, 0.105, 0.375, 0.335])
            ax.axvspan(target - self.cfg.half_band_hz, target + self.cfg.half_band_hz, color="0.87", lw=0, zorder=0)
            draw(ax, target - half_width_hz, target + half_width_hz, 0.8)
            ax.scatter(row[f"f{h}"], row[f"A{h}"], color="red", s=30, zorder=3)
            ax.text(0.02, 0.96, rf"${h}\times$BPFO", transform=ax.transAxes, color="red", fontsize=13, va="top")
        self._save(fig, path, pdf=False, dpi=400)

    # ----- Figs. 6, 7, 9 and 11 ------------------------------------------------
    def _feature_space(self):
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(5.0, 4.2))
        ax = fig.add_axes(self.AXES)
        ax.set_xlabel(r"$A_1$ ($1\times$BPFO amplitude)", fontsize=14)
        ax.set_ylabel(r"$A_2$ ($2\times$BPFO amplitude)", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.grid(True, ls="--", alpha=0.4)
        return fig, ax

    def _finish(self, ax, handles, location="best") -> None:
        self._powers(ax.xaxis)
        self._powers(ax.yaxis)
        ax.locator_params(axis="both", nbins=6)
        ax.legend(handles=handles, loc=location, fontsize=11.5, labelspacing=0.3, handletextpad=0.3)

    @staticmethod
    def _limits(points: np.ndarray, legend_room: int):
        """Axis limits with room for the legend on the right."""
        margin = 0.05 * np.ptp(points, axis=0)
        low, high = np.maximum(points.min(axis=0) - margin, 0), points.max(axis=0) + margin
        high[0] += legend_room * margin[0]
        return low, high

    def _groups(self, groups: Sequence[np.ndarray], names: Sequence[str], mean_name: str, limits, path: Path,
                pdf: bool) -> None:
        """Observations, convex hull and mean of each group. The legend gives the hull dispersion in units of 10^-4."""
        from matplotlib.lines import Line2D
        fig, ax = self._feature_space()
        handles = []
        for points, name, colour, marker in zip(groups, names, self.COLOURS, self.MARKERS):
            ax.scatter(points[:, 0], points[:, 1], color=colour, marker=marker, s=32, alpha=0.45)
            outline = np.append((hull := Indicators.hull(points)).vertices, hull.vertices[0])
            ax.plot(points[outline, 0], points[outline, 1], color=colour, ls="--", lw=1.5, alpha=0.8)
            ax.fill(points[outline, 0], points[outline, 1], color=colour, alpha=0.10)
            ax.scatter(*points.mean(axis=0), marker="D", s=70, color=colour, edgecolor="black", lw=1.2, zorder=4)
            handles.append(Line2D([], [], color=colour, marker=marker, ls="None", markersize=7,
                                  label=f"{name}: {Indicators.hull_dispersion(points) * 1e4:.2f}"))
        handles.append(Line2D([], [], color="black", marker="D", ls="None", markerfacecolor="white",
                              markersize=7, label=mean_name))
        ax.set(xlim=(limits[0][0], limits[1][0]), ylim=(limits[0][1], limits[1][1]))
        self._finish(ax, handles)
        self._save(fig, path, pdf)

    def within_assembly(self, features: FeatureTables, bearing: str, test_session: str, folder: Path, pdf: bool = True) -> None:
        """Figs. 6 and 7: segments of the five recordings of each case."""
        x = features.array(bearing, "segmented")[TEST_SESSIONS.index(test_session)]
        limits = self._limits(x.reshape(-1, 2), legend_room=2)
        for case, recordings in zip(CASES, x):
            self._groups(recordings, [f"$R_{r}$" for r in range(1, len(recordings) + 1)], "Mean", limits,
                         Path(folder) / f"fig_within_case_{bearing}_{test_session}_{case}", pdf)

    def between_cases(self, features: FeatureTables, bearing: str, test_session: str, folder: Path, pdf: bool = True) -> None:
        """Fig. 9: observations of the four cases of one test session."""
        for signal in SIGNALS:
            x = features.array(bearing, signal)[TEST_SESSIONS.index(test_session)].reshape(len(CASES), -1, 2)
            self._groups(x, [self._label(c) for c in CASES], "Centroid", self._limits(x.reshape(-1, 2), legend_room=6),
                         Path(folder) / f"fig_across_case_{bearing}_{test_session}_{signal}", pdf)

    def centroids(self, features: FeatureTables, signal: str, folder: Path) -> None:
        """Fig. 11: centroids of all the assembly states, with the smallest separation Delta."""
        from matplotlib.lines import Line2D
        fig, ax = self._feature_space()
        centroid = {b: features.array(b, signal).mean(axis=(2, 3)) for b in BEARINGS}
        edge = dict(edgecolor="black", lw=0.7, zorder=3)
        for b, (i, marker) in itertools.product(BEARINGS, enumerate(self.MARKERS[:len(TEST_SESSIONS)])):
            ax.scatter(*centroid[b][i].T, color=self.BEARING_COLOUR[b], marker=marker, s=90 if marker == "*" else 50, **edge)
        healthy, damaged = (centroid[b].reshape(-1, 2) for b in BEARINGS)
        distance = np.linalg.norm(healthy[:, None] - damaged[None], axis=2)
        i, j = np.unravel_index(np.argmin(distance), distance.shape)
        ax.plot(*np.stack([healthy[i], damaged[j]]).T, color="black", ls="--", lw=1.3, zorder=2)
        handles = [Line2D([], [], color=self.BEARING_COLOUR[b], marker="s", ls="None", markersize=8,
                          markeredgecolor="black", markeredgewidth=0.7, label=f"{b.capitalize()} bearing") for b in BEARINGS]
        handles += [Line2D([], [], color="white", marker=m, ls="None", markersize=10 if m == "*" else 7.5,
                           markeredgecolor="black", label=self._label(t)) for t, m in zip(TEST_SESSIONS, self.MARKERS)]
        handles.append(Line2D([], [], color="black", ls="--", lw=1.3, label=rf"$\Delta$: {distance.min() * 1e4:.2f}"))
        points = np.vstack([healthy, damaged])
        high = points.max(axis=0) + 0.06 * np.ptp(points, axis=0)
        ax.set(xlim=(0, high[0]), ylim=(0, high[1]))
        self._finish(ax, handles, "upper left")
        self._save(fig, Path(folder) / f"fig_cluster_map_{signal}", pdf=True)

    # ----- Figs. 8 and 10 --------------------------------------------------------
    def heatmap(self, indicators: pd.DataFrame, indicator: str, bearing: str, signal: str, folder: Path) -> None:
        """Fig. 8 (D_Sigma) or Fig. 10 (S) for one bearing and signal length, in units of 10^-4."""
        import matplotlib.pyplot as plt
        symbol, colour_map, file_name = {"D_Sigma": (r"D_\Sigma", "viridis", "D_sigma"), "S": ("S", "plasma", "S")}[indicator]
        cases = CASES if indicator == "D_Sigma" else CASES[1:]
        t = indicators[(indicators.bearing == bearing) & (indicators.signal == signal)]
        values = 1e4 * t.pivot(index="test_session", columns="case", values=indicator)[list(cases)].to_numpy()
        fig, ax = plt.subplots(figsize=(5.0, 4.2))
        image = ax.imshow(values, cmap=colour_map, aspect="auto")
        for (i, j), value in np.ndenumerate(values):      # black or white text, whichever has the higher contrast
            rgb = np.array(image.cmap(image.norm(value))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            luminance = linear @ [0.2126, 0.7152, 0.0722]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=14,
                    color="white" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else "black")
        ax.set_xticks(range(len(cases)), [self._label(c) for c in cases])
        ax.set_yticks(range(len(TEST_SESSIONS)), [self._label(s) for s in TEST_SESSIONS])
        ax.set(xlabel="Case" if indicator == "D_Sigma" else "Intervention case", ylabel="Test session")
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.ax.tick_params(labelsize=11)
        bar.set_label(rf"${symbol}~(\times 10^{{-4}})$", fontsize=16)
        fig.tight_layout()
        self._save(fig, Path(folder) / f"fig_heatmap_{file_name}_{bearing}_{signal}", pdf=False, same_size=False)


# =============================================================================
# Tests of the code
# =============================================================================

def run_self_tests() -> None:
    """Tests each part of the code on cases with a known answer."""
    rng, cfg = np.random.default_rng(0), Config()

    # The squared envelope of (1 + m cos(wt)) sin(2 pi 3000 t) has the amplitudes 2m and m^2 / 2 at 1xBPFO and
    # 2xBPFO. Both signal lengths must give these amplitudes with an error below 1%.
    t = np.arange(cfg.n_samples) / cfg.sampling_hz
    x = (1 + 0.5 * np.cos(2 * np.pi * cfg.bpfo_hz * t)) * np.sin(2 * np.pi * 3000 * t)
    processor = SESProcessor(cfg)
    for signal in (x, x[:cfg.segment_samples]):
        row, _ = processor.features(signal)
        assert abs(row["A1"] - 1.0) < 0.01 and abs(row["A2"] / 0.125 - 1) < 0.01, "SES amplitudes"
        assert abs(row["f1"] - cfg.bpfo_hz) < 0.05, "SES frequency"
    scaled, row = processor.features(3 * x)[0], processor.features(x)[0]
    assert abs(scaled["A1"] / row["A1"] - 9) < 1e-9, "The SES changes with the square of the signal amplitude"
    assert abs(scaled["A1"] / scaled["mean_square"] * row["mean_square"] / row["A1"] - 1) < 1e-9, "Normalised features"

    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert abs(Indicators.hull_dispersion(square) - 1) < 1e-12, "Hull dispersion"
    assert np.isnan(Indicators.hull_dispersion(np.array([[0, 0], [1, 1], [2, 2]], float))), "Hull of points on a line"
    points = rng.normal(size=(100_000, 2)) * [2, 8]
    assert abs(Indicators.covariance_dispersion(points) - 4) < 0.05, "Covariance dispersion"

    y = rng.normal(0, 2, (2000, 1, 1)) + rng.normal(0, 1, (2000, 4, 1)) + rng.normal(0, 0.5, (2000, 4, 5))
    estimate = VarianceComponents.estimate(y)
    assert abs(estimate["s_r"] - 0.5) < 0.01 and abs(estimate["ICC_T"] - 4 / 5.25) < 0.03, "Variance components"
    p = [StatisticalTests.f_tests(rng.normal(size=(4, 4, 5))) for _ in range(2000)]
    for name in ("p_C", "p_T"):
        assert abs(np.mean([q[name] < 0.05 for q in p]) - 0.05) < 0.02, "False-positive rate of the F-tests"

    a = rng.normal(size=(5, 2))
    assert StatisticalTests.permutation_test(a, a) == 1.0, "Permutation test, same recordings"
    assert abs(StatisticalTests.permutation_test(a, a + 100) - 2 / 252) < 1e-12, "Permutation test, smallest p-value"
    adjusted = StatisticalTests.benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adjusted, [0.04, 0.16 / 3, 0.16 / 3, 0.5]), "Benjamini-Hochberg procedure"
    print("All the tests passed.")
