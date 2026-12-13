"""
uncertainty_core.py
===================

Core code for the paper
    "A Framework for Characterising Dataset-Level Uncertainty in Experimental
     Condition-Monitoring Datasets: A Rolling-Element Bearing Case Study"

The module is organised into small, independently testable classes:

    Config              all experiment and processing settings in one place
    RawDataLoader       reads one recording from the raw Excel files
    SESProcessor        Hilbert squared envelope spectrum and band-limited peak picking
    FeatureExtractor    full-signal and 1 s segmented (A1, A2) features and the mean square
                        (RMS^2) of every recording and segment
    FeatureStore        saves / loads the feature tables (CSV), returns point sets and gives
                        the normalised feature variant (SES / RMS^2)
    Geometry            centroid, hull dispersion, covariance dispersion, centroid shift and
                        Mahalanobis centroid shift
    MetricTable         D_hull, D_Sigma, S, S_M and rho_Sigma for every assembly state
    Inference           recording-level bootstrap, jackknife and exact permutation test
    ScreeningSweep      sensitivity of D_hull to the screening threshold
    VarianceComponents  ISO 5725 style nested variance components (s_r, s_I, ICC)
    GlobalTest          nested ANOVA F-tests (and permutation versions) of the assembly-state
                        and test-session effects
    TaskCheck           separation Delta between health states and range delta within each,
                        with the conservative (min / max), median and mean versions
    SmallSampleCheck    multiple-comparison adjustment, chance detections, centroid-shift
                        noise floor and the small-sample bias of D_Sigma
    SegmentDependence   correlation of the 1 s segments within a recording and the
                        effective number of independent points
    SampleSizeCheck     full-signal vs segmented dispersion (hull vs covariance, subsampling)
    SyntheticCheck      behaviour of rho_Sigma and the permutation test on synthetic data,
                        with independent or correlated (clustered) points, and the detection
                        rate against the number of recordings
    DesignChecks        leave-one-session-out sensitivity, crossed check of the case effect,
                        drift with recording order, signal power, separation of individual
                        observations and other checks quoted in the paper
    Plotter            all data figures of the paper and the supplementary material

Notation (paper):
    feature vector  x_k = (A1_k, A2_k), the SES peak amplitudes at 1x and 2x BPFO
    normalised      x_k / RMS_k^2, with RMS_k^2 the mean square of the analysed signal
    assembly state  one intervention case (C1 to C4) within one test session (T1 to T4)
    centroid        mu = mean of all points in a set
    dispersion      D_hull = sqrt(Area(convex hull));  D_Sigma = det(Sigma_hat)^(1/4)
    centroid shift  S(Cj) = || mu(Cj) - mu(C1) ||_2
    Mahalanobis     S_M(Cj) = sqrt( (mu(Cj) - mu(C1))^T Sigma_pool^-1 (mu(Cj) - mu(C1)) )
    effect size     rho_Sigma(Cj) = S(Cj) / D_Sigma,pool,  Sigma_pool = (Sigma_C1 + Sigma_Cj) / 2
    precision       s_r repeatability, s_I intermediate precision (ISO 5725-3: same laboratory,
                    operator and equipment; different test sessions and assemblies)
    task check      Delta = distance between healthy and damaged centroids (fault detection),
                    delta = distance between two centroids of the same health state
"""

from __future__ import annotations

import itertools
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
import pandas as pd
from scipy.fft import fft as _fft
from scipy.signal import hilbert as _hilbert
from scipy.spatial import ConvexHull
from scipy.spatial import QhullError

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HEALTH_STATES: Tuple[str, ...] = ("healthy", "damaged")
TESTS: Tuple[str, ...] = ("T1", "T2", "T3", "T4")
CASES: Tuple[str, ...] = ("C1", "C2", "C3", "C4")
LEVELS: Tuple[str, ...] = ("full", "segmented")


@dataclass
class Config:
    """All settings for the case study"""

    # Paths
    data_root: Path = Path(".")
    output_dir: Path = Path("outputs")

    # Acquisition
    fs: int = 48_000                 # sampling frequency [Hz]
    duration_s: float = 10.0         # analysed length of every recording [s]
    channel_col: int = 2             # Excel column of the accelerometer used ("X - Axis", hardware channel 2)
    channel_label_contains: str = "X"  # sanity check on the column header text
    data_start_row: int = 49         # first numeric row when the sheet is read with header=None

    # Signal processing
    segment_s: float = 1.0           # segment length [s]
    nfft: int = 2 ** 22              # FFT length
    bpfo_hz: float = 276.27          # BPFO at the nominal 2000 rpm [Hz]
    harmonics: Tuple[int, ...] = (1, 2)
    half_band_hz: float = 5.0        # peak search band: theoretical harmonic +/- half_band_hz

    # Experimental design and folder names
    n_recordings: int = 5
    health_folder: Dict[str, str] = field(default_factory=lambda: {"healthy": "Healthy", "damaged": "Damage"})
    case_folder: Dict[str, str] = field(default_factory=lambda: {
        "C1": "Baseline", "C2": "Visual", "C3": "No Outerrace", "C4": "Outerrace"})

    # Analysis settings
    outlier_pct: float = 85.0        # hull screening threshold used for segmented sets (dissertation)
    sweep_pcts: Tuple[float, ...] = (70.0, 80.0, 85.0, 90.0, 95.0, 100.0)
    n_boot: int = 2000
    n_perm_global: int = 10000       # Monte Carlo relabellings for the permutation version of the global test
    alpha: float = 0.05
    seed: int = 20261003
    representative_test: str = "T2"

    # ----- derived ---------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return int(round(self.fs * self.duration_s))

    @property
    def segment_len(self) -> int:
        return int(round(self.fs * self.segment_s))

    @property
    def n_segments(self) -> int:
        return self.n_samples // self.segment_len

    @property
    def targets_hz(self) -> List[float]:
        return [h * self.bpfo_hz for h in self.harmonics]

    def rng(self, offset: int = 0) -> np.random.Generator:
        """Independent, reproducible random stream for each analysis."""
        return np.random.default_rng(self.seed + offset)

    def subdir(self, name: str) -> Path:
        p = Path(self.output_dir) / name
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------

class RawDataLoader:
    """Reads the analysed channel of one recording from the raw Excel files.

    Folder layout:  <data_root>/<Healthy|Damage>/Test <k>/<case folder>/Test <r>.xlsx
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        try:
            import python_calamine  # noqa: F401
            self.engine = "calamine"     # about 3x faster than openpyxl
        except ImportError:
            self.engine = "openpyxl"

    def path(self, health: str, test: str, case: str, recording: int) -> Path:
        folder = (Path(self.cfg.data_root) / self.cfg.health_folder[health]
                  / f"Test {test[1:]}" / self.cfg.case_folder[case])
        stem = f"Test {recording}"
        for ext in (".xlsx", ".XLSX", ".Xlsx"):
            p = folder / f"{stem}{ext}"
            if p.exists():
                return p
        # case-insensitive fallback
        if folder.exists():
            for p in folder.iterdir():
                if p.stem == stem and p.suffix.lower() == ".xlsx":
                    return p
        raise FileNotFoundError(f"No Excel file for {health} {test} {case} R{recording} in {folder}")

    def design(self) -> List[Tuple[str, str, str, int]]:
        """All (health, test, case, recording) combinations of the design."""
        return [(h, t, c, r) for h in HEALTH_STATES for t in TESTS for c in CASES
                for r in range(1, self.cfg.n_recordings + 1)]

    def check_files(self) -> pd.DataFrame:
        rows = []
        for h, t, c, r in self.design():
            try:
                p = self.path(h, t, c, r)
                rows.append(dict(health=h, test=t, case=c, recording=r, path=str(p),
                                 exists=True, size_bytes=p.stat().st_size))
            except FileNotFoundError:
                rows.append(dict(health=h, test=t, case=c, recording=r, path="", exists=False, size_bytes=np.nan))
        return pd.DataFrame(rows)

    def load(self, path: Path) -> np.ndarray:
        """Return the first `duration_s` seconds of the analysed channel as float64."""
        df = pd.read_excel(path, header=None, usecols=[self.cfg.channel_col], engine=self.engine)
        label = str(df.iloc[1, 0])
        # the axis letter must not be part of a longer word (so "Y - AXIS" is rejected)
        if not re.search(rf"(?<![A-Za-z]){re.escape(self.cfg.channel_label_contains)}", label):
            raise ValueError(f"{path}: column {self.cfg.channel_col} header is '{label}', "
                             f"expected it to contain '{self.cfg.channel_label_contains}'")
        x = pd.to_numeric(df.iloc[self.cfg.data_start_row:, 0], errors="coerce").to_numpy(dtype=float)
        x = x[: self.cfg.n_samples]
        if x.size < self.cfg.n_samples:
            raise ValueError(f"{path}: only {x.size} samples, {self.cfg.n_samples} required")
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{path}: non-numeric values inside the analysed {self.cfg.duration_s} s")
        return x


# ---------------------------------------------------------------------------
# Signal processing
# ---------------------------------------------------------------------------

class SESProcessor:
    """Hilbert-transform squared envelope spectrum (SES) and band-limited peak picking.

    SES(f) = (2 / N) |FFT_nfft( |x + j H{x}|^2 - mean )|  (one-sided, N = number of samples)
    The selected peak for harmonic h is the maximum of the SES inside
    [h*BPFO - half_band, h*BPFO + half_band].
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.freq = np.arange(cfg.nfft // 2) * (cfg.fs / cfg.nfft)
        self._bands = [np.where((self.freq >= f - cfg.half_band_hz) & (self.freq <= f + cfg.half_band_hz))[0]
                       for f in cfg.targets_hz]

    def ses(self, x: np.ndarray) -> np.ndarray:
        """One-sided SES with the 2/N amplitude scaling.

        The FFT is zero-padded to nfft points, so nfft must not be shorter than the signal:
        a shorter FFT would truncate the signal and make the 2/N scaling wrong. As in the
        dissertation pipeline, the mean of the signal x itself is not removed before the
        Hilbert transform; only the mean of the squared envelope is removed.
        """
        if len(x) > self.cfg.nfft:
            raise ValueError(f"nfft = {self.cfg.nfft} is shorter than the signal ({len(x)} samples); "
                             "the FFT would truncate the signal")
        env2 = np.abs(_hilbert(x)) ** 2
        env2 = env2 - env2.mean()
        spec = np.abs(_fft(env2, self.cfg.nfft)) / len(x)
        return spec[: self.cfg.nfft // 2] * 2.0

    def pick_peaks(self, spec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (amplitudes, frequencies) of the selected peaks, one per harmonic."""
        amps, freqs = [], []
        for idx in self._bands:
            k = idx[np.argmax(spec[idx])]
            amps.append(spec[k])
            freqs.append(self.freq[k])
        return np.array(amps), np.array(freqs)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """Full-signal and segmented (A1, A2) features for every recording.

    Besides the peak amplitudes, the mean square of the analysed signal (rms2 = mean(x^2),
    the total signal power) and its mean value (dc) are stored for the full signal and for
    every segment. rms2 is used for the normalised feature variant A / rms2: the SES scales
    with the square of the signal amplitude, so this ratio does not change when the whole
    signal is scaled (for example by a change of the transmission path).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.proc = SESProcessor(cfg)
        self.loader = RawDataLoader(cfg)

    @staticmethod
    def power(x: np.ndarray) -> Dict[str, float]:
        """Mean square (total signal power) and mean value of a signal."""
        return dict(rms2=float(np.mean(x ** 2)), dc=float(np.mean(x)))

    def recording_features(self, x: np.ndarray, keep_spectra: bool = False):
        """Features of one recording.

        Returns (full_row, segment_rows, spectra) where spectra = (ses_full, ses_seg1)
        when keep_spectra is True (used for the peak verification plots).
        """
        spec_full = self.proc.ses(x)
        a_full, f_full = self.proc.pick_peaks(spec_full)
        full_row = dict(A1=a_full[0], A2=a_full[1], f1=f_full[0], f2=f_full[1], **self.power(x))
        seg_rows, spec_seg1 = [], None
        L = self.cfg.segment_len
        for s in range(self.cfg.n_segments):
            xs = x[s * L:(s + 1) * L]
            spec = self.proc.ses(xs)
            a, f = self.proc.pick_peaks(spec)
            seg_rows.append(dict(segment=s + 1, A1=a[0], A2=a[1], f1=f[0], f2=f[1], **self.power(xs)))
            if s == 0 and keep_spectra:
                spec_seg1 = spec
        spectra = (spec_full, spec_seg1) if keep_spectra else None
        return full_row, seg_rows, spectra

    def process_file(self, key: Tuple[str, str, str, int], peak_plot_dir: Optional[Path] = None):
        h, t, c, r = key
        x = self.loader.load(self.loader.path(h, t, c, r))
        full_row, seg_rows, spectra = self.recording_features(x, keep_spectra=peak_plot_dir is not None)
        ids = dict(health=h, test=t, case=c, recording=r)
        full = [{**ids, **full_row}]
        seg = [{**ids, **row} for row in seg_rows]
        if peak_plot_dir is not None:
            pl = Plotter(self.cfg)
            tag = f"{h}_{t}_{c}_R{r}"
            pl.peak_verification(self.proc.freq, spectra[0], full_row,
                                 save_path=Path(peak_plot_dir) / f"peaks_{tag}_full.png")
            s1 = seg_rows[0]
            pl.peak_verification(self.proc.freq, spectra[1], s1,
                                 save_path=Path(peak_plot_dir) / f"peaks_{tag}_segment01.png")
        return full, seg

    def extract_all(self, keys: Optional[Sequence[Tuple[str, str, str, int]]] = None,
                    n_jobs: int = 1, peak_plot_dir: Optional[Path] = None,
                    verbose: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Extract features for all recordings (or the given subset).

        n_jobs > 1 uses separate processes (works in Jupyter on Windows because the
        worker function lives in this importable module).
        """
        keys = list(keys) if keys is not None else self.loader.design()
        if peak_plot_dir is not None:
            Path(peak_plot_dir).mkdir(parents=True, exist_ok=True)
        full_rows, seg_rows = [], []
        t0 = time.time()
        if n_jobs <= 1:
            for i, key in enumerate(keys, 1):
                f, s = self.process_file(key, peak_plot_dir)
                full_rows += f
                seg_rows += s
                if verbose and (i % 10 == 0 or i == len(keys)):
                    print(f"[{i:3d}/{len(keys)}] done  ({time.time() - t0:6.0f} s)", flush=True)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                futs = {ex.submit(_process_file_worker, self.cfg, key, peak_plot_dir): key for key in keys}
                for i, fut in enumerate(as_completed(futs), 1):
                    f, s = fut.result()
                    full_rows += f
                    seg_rows += s
                    if verbose and (i % 10 == 0 or i == len(keys)):
                        print(f"[{i:3d}/{len(keys)}] done  ({time.time() - t0:6.0f} s)", flush=True)
        full = pd.DataFrame(full_rows).sort_values(["health", "test", "case", "recording"]).reset_index(drop=True)
        seg = (pd.DataFrame(seg_rows).sort_values(["health", "test", "case", "recording", "segment"])
               .reset_index(drop=True))
        return full, seg


def _process_file_worker(cfg: Config, key, peak_plot_dir):
    import matplotlib
    matplotlib.use("Agg")
    return FeatureExtractor(cfg).process_file(key, peak_plot_dir)


# ---------------------------------------------------------------------------
# Feature storage and access
# ---------------------------------------------------------------------------

class FeatureStore:
    """Feature tables on disk (CSV) and convenient access to point sets.

    `variant` is "unnormalised" (SES peak amplitudes, the main case of the paper) or
    "normalised" (amplitudes divided by the mean square of the signal or segment they
    were computed from). All analyses read the columns A1 and A2, so they run unchanged
    on either variant.
    """

    FULL_FILE = "features_full.csv"
    SEG_FILE = "features_segmented.csv"
    VARIANTS = ("unnormalised", "normalised")

    def __init__(self, full: pd.DataFrame, segmented: pd.DataFrame, variant: str = "unnormalised"):
        self.full = full
        self.segmented = segmented
        self.variant = variant

    @property
    def has_power(self) -> bool:
        """True when the tables hold the mean square rms2 (feature tables made by 01_extract_features.ipynb)."""
        return "rms2" in self.full.columns and "rms2" in self.segmented.columns

    def normalised(self) -> "FeatureStore":
        """Copy of the store with A1 and A2 divided by rms2 of the same signal or segment."""
        if not self.has_power:
            raise ValueError("The feature tables have no 'rms2' column: rerun 01_extract_features.ipynb "
                             "to obtain the normalised features.")
        out = []
        for df in (self.full, self.segmented):
            d = df.copy()
            for k in ("A1", "A2"):
                d[f"{k}_unnormalised"] = d[k]
                d[k] = d[k] / d["rms2"]
            out.append(d)
        return FeatureStore(out[0], out[1], variant="normalised")

    def variant_store(self, variant: str) -> "FeatureStore":
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown feature variant '{variant}'")
        return self if variant == "unnormalised" else self.normalised()

    # ----- I/O ---------------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.full.to_csv(folder / self.FULL_FILE, index=False, float_format="%.10e")
        self.segmented.to_csv(folder / self.SEG_FILE, index=False, float_format="%.10e")

    @classmethod
    def load(cls, folder: Path) -> "FeatureStore":
        folder = Path(folder)
        return cls(pd.read_csv(folder / cls.FULL_FILE), pd.read_csv(folder / cls.SEG_FILE))

    # ----- access ------------------------------------------------------------
    def table(self, level: str) -> pd.DataFrame:
        return self.full if level == "full" else self.segmented

    def points(self, health: str, test: str, case: str, level: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (points (n, 2), recording label per point)."""
        df = self.table(level)
        sub = df[(df.health == health) & (df.test == test) & (df.case == case)]
        sort_cols = ["recording", "segment"] if level == "segmented" else ["recording"]
        sub = sub.sort_values(sort_cols)
        return sub[["A1", "A2"]].to_numpy(dtype=float), sub["recording"].to_numpy()

    def cells(self) -> List[Tuple[str, str, str]]:
        """All (health state, test session, case) combinations, i.e. all assembly states."""
        return [(h, t, c) for h in HEALTH_STATES for t in TESTS for c in CASES]


# ---------------------------------------------------------------------------
# Geometry of point sets
# ---------------------------------------------------------------------------

class Geometry:
    """Point-set indicators in the 2-D feature space."""

    @staticmethod
    def n_distinct(P: np.ndarray) -> int:
        return len(np.unique(np.round(P, 15), axis=0))

    @staticmethod
    def centroid(P: np.ndarray) -> np.ndarray:
        return P.mean(axis=0)

    @staticmethod
    def screen_mask(P: np.ndarray, pct: float) -> np.ndarray:
        """Dissertation screening rule: keep points whose distance from the mean is
        at most pct % of the largest distance. pct = 100 keeps every point.

        For pct < 100 the rule always removes at least the point furthest from the mean, so
        it trims the extreme points of every set rather than detecting outliers."""
        if pct >= 100.0 or len(P) < 3:
            return np.ones(len(P), dtype=bool)
        d = np.linalg.norm(P - P.mean(axis=0), axis=1)
        return d <= (pct / 100.0) * d.max()

    @staticmethod
    def hull(P: np.ndarray) -> Optional[ConvexHull]:
        """Convex hull, or None for degenerate sets (fewer than 3 distinct or collinear points)."""
        if Geometry.n_distinct(P) < 3:
            return None
        try:
            return ConvexHull(P)
        except QhullError:
            return None

    @staticmethod
    def hull_dispersion(P: np.ndarray, pct: float = 100.0) -> float:
        """D_hull = sqrt(Area(H)) of the (optionally screened) set; NaN when the hull is degenerate."""
        Q = P[Geometry.screen_mask(P, pct)]
        H = Geometry.hull(Q)
        return float(np.sqrt(H.volume)) if H is not None else np.nan

    @staticmethod
    def cov(P: np.ndarray) -> np.ndarray:
        return np.cov(P, rowvar=False, ddof=1)

    @staticmethod
    def cov_dispersion(P: np.ndarray) -> float:
        """D_Sigma = det(Sigma_hat)^(1/4); same units as the features."""
        if Geometry.n_distinct(P) < 3:
            return np.nan
        det = float(np.linalg.det(Geometry.cov(P)))
        return det ** 0.25 if det > 0 else np.nan

    @staticmethod
    def pooled_cov_dispersion(P1: np.ndarray, P2: np.ndarray) -> float:
        """det((Sigma_1 + Sigma_2) / 2)^(1/4)."""
        if Geometry.n_distinct(P1) < 3 or Geometry.n_distinct(P2) < 3:
            return np.nan
        det = float(np.linalg.det(0.5 * (Geometry.cov(P1) + Geometry.cov(P2))))
        return det ** 0.25 if det > 0 else np.nan

    @staticmethod
    def pooled_cov_dispersion_any(P1: np.ndarray, P2: np.ndarray, rtol: float = 1e-12) -> float:
        """det((Sigma_1 + Sigma_2) / 2)^(1/4), requiring only that the pooled covariance is non-singular.

        Used in the bootstrap of rho_Sigma: a resample in which one set has fewer than three
        distinct recordings has a singular covariance of its own, but the pooled covariance can
        still be invertible, so the resample is kept instead of being left out.
        """
        if len(P1) < 2 or len(P2) < 2:
            return np.nan
        Sp = 0.5 * (Geometry.cov(P1) + Geometry.cov(P2))
        det = float(np.linalg.det(Sp))
        scale = (np.trace(Sp) / Sp.shape[0]) ** Sp.shape[0]
        return det ** 0.25 if (scale > 0 and det > rtol * scale) else np.nan

    @staticmethod
    def shift(P_case: np.ndarray, P_base: np.ndarray) -> float:
        """Centroid shift S = || mu(case) - mu(baseline) ||_2."""
        return float(np.linalg.norm(P_case.mean(axis=0) - P_base.mean(axis=0)))

    @staticmethod
    def mahalanobis_shift(P_case: np.ndarray, P_base: np.ndarray) -> float:
        """Mahalanobis centroid shift S_M = sqrt(d^T Sigma_pool^-1 d), d = mu(case) - mu(baseline),
        Sigma_pool = (Sigma_case + Sigma_base) / 2 (the same pooled covariance as in rho_Sigma).

        S_M is dimensionless and measures the shift in units of the spread in the direction
        of the shift, whereas rho_Sigma divides the Euclidean shift by an average spread.
        """
        if Geometry.n_distinct(P_case) < 3 or Geometry.n_distinct(P_base) < 3:
            return np.nan
        Sp = 0.5 * (Geometry.cov(P_case) + Geometry.cov(P_base))
        if np.linalg.det(Sp) <= 0:
            return np.nan
        d = P_case.mean(axis=0) - P_base.mean(axis=0)
        return float(np.sqrt(d @ np.linalg.solve(Sp, d)))


# ---------------------------------------------------------------------------
# Metric table
# ---------------------------------------------------------------------------

class MetricTable:
    """D_hull, D_Sigma, S, S_M and rho_Sigma for every assembly state (health state,
    test session, case) and signal length (full or segmented).

    Screening (cfg.outlier_pct) is applied to the hull of segmented sets only,
    as in the dissertation; S, S_M and D_Sigma always use all points.
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store

    def hull_pct(self, level: str) -> float:
        return self.cfg.outlier_pct if level == "segmented" else 100.0

    def cell(self, health: str, test: str, case: str, level: str, pct: Optional[float] = None) -> Dict:
        pct = self.hull_pct(level) if pct is None else pct
        P, _ = self.store.points(health, test, case, level)
        Pb, _ = self.store.points(health, test, "C1", level)
        mu = Geometry.centroid(P)
        row = dict(health=health, test=test, case=case, level=level, n=len(P),
                   mu_A1=mu[0], mu_A2=mu[1],
                   D_hull=Geometry.hull_dispersion(P, pct), D_sigma=Geometry.cov_dispersion(P))
        if case == "C1":
            row.update(S=np.nan, S_M=np.nan, D_sigma_pool=np.nan, rho_sigma=np.nan)
        else:
            S = Geometry.shift(P, Pb)
            Dp = Geometry.pooled_cov_dispersion(P, Pb)
            row.update(S=S, S_M=Geometry.mahalanobis_shift(P, Pb), D_sigma_pool=Dp, rho_sigma=S / Dp)
        return row

    def build(self) -> pd.DataFrame:
        rows = [self.cell(h, t, c, lv) for lv in LEVELS for (h, t, c) in self.store.cells()]
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Inference: bootstrap, jackknife, permutation
# ---------------------------------------------------------------------------

class Inference:
    """Uncertainty on the indicators, with the recording as the unit of repetition.

    * Bootstrap: whole recordings are resampled with replacement (for segmented sets
      a recording carries all of its segments). Used for S, S_M, D_Sigma and rho_Sigma.
    * Jackknife: leave-one-recording-out, used for the convex-hull dispersion D_hull
      (a percentile bootstrap is not valid for a hull area because a resample's hull
      always lies inside the original hull).
    * Permutation test of "no intervention effect": the recordings of C1 and Cj are
      relabelled in all C(10, 5) = 252 ways; statistic S (and, for comparison, S_M).
      Both statistics are symmetric in the two sets, so a relabelling and its complement
      give the same value and the smallest attainable p-value is 2/252.
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store

    @staticmethod
    def _groups(P: np.ndarray, g: np.ndarray) -> List[np.ndarray]:
        return [P[g == k] for k in np.unique(g)]

    _MASKS: Dict[Tuple[int, int], np.ndarray] = {}

    @classmethod
    def _masks(cls, n_groups: int, n_first: int) -> np.ndarray:
        """All relabellings as a boolean matrix (n_relabellings, n_groups); True = first set."""
        key = (n_groups, n_first)
        if key not in cls._MASKS:
            combs = list(itertools.combinations(range(n_groups), n_first))
            M = np.zeros((len(combs), n_groups), dtype=bool)
            for i, comb in enumerate(combs):
                M[i, list(comb)] = True
            cls._MASKS[key] = M
        return cls._MASKS[key]

    @staticmethod
    def relabelled_stats(groups: Sequence[np.ndarray], n_first: int, mahalanobis: bool = True) -> Dict[str, np.ndarray]:
        """S (and S_M) for every relabelling of whole groups (recordings) into two sets.

        The relabelling that keeps the first n_first groups together is the observed one.
        """
        M = Inference._masks(len(groups), n_first).astype(float)
        Mc = 1.0 - M
        cnt = np.array([len(G) for G in groups], dtype=float)
        s = np.array([G.sum(axis=0) for G in groups])
        n1, n2 = M @ cnt, Mc @ cnt
        m1, m2 = (M @ s) / n1[:, None], (Mc @ s) / n2[:, None]
        d = m1 - m2
        out = dict(S=np.linalg.norm(d, axis=1))
        if mahalanobis:
            sxx = np.array([G.T @ G for G in groups])                      # (G, 2, 2)
            c1 = (np.einsum("kg,gij->kij", M, sxx) - n1[:, None, None] * np.einsum("ki,kj->kij", m1, m1)) \
                / (n1 - 1)[:, None, None]
            c2 = (np.einsum("kg,gij->kij", Mc, sxx) - n2[:, None, None] * np.einsum("ki,kj->kij", m2, m2)) \
                / (n2 - 1)[:, None, None]
            Sp = 0.5 * (c1 + c2)
            det = np.linalg.det(Sp)
            SM = np.full(len(d), np.nan)
            ok = det > 0
            if ok.any():
                sol = np.linalg.solve(Sp[ok], d[ok][:, :, None])[:, :, 0]
                SM[ok] = np.sqrt(np.einsum("ki,ki->k", d[ok], sol))
            out["S_M"] = SM
        return out

    # ----- bootstrap ---------------------------------------------------------
    def bootstrap_cell(self, health: str, test: str, case: str, level: str,
                       rng: np.random.Generator, n_boot: Optional[int] = None) -> Dict:
        n_boot = n_boot or self.cfg.n_boot
        P, g = self.store.points(health, test, case, level)
        Pb, gb = self.store.points(health, test, "C1", level)
        Gc, Gb = self._groups(P, g), self._groups(Pb, gb)
        out = {k: [] for k in ("S", "S_M", "D_sigma", "rho_sigma")}
        for _ in range(n_boot):
            Pc_s = np.vstack([Gc[i] for i in rng.integers(0, len(Gc), len(Gc))])
            Pb_s = np.vstack([Gb[i] for i in rng.integers(0, len(Gb), len(Gb))])
            out["D_sigma"].append(Geometry.cov_dispersion(Pc_s))
            if case != "C1":
                S = Geometry.shift(Pc_s, Pb_s)
                out["S"].append(S)
                out["S_M"].append(Geometry.mahalanobis_shift(Pc_s, Pb_s))
                out["rho_sigma"].append(S / Geometry.pooled_cov_dispersion_any(Pc_s, Pb_s))
        row = dict(health=health, test=test, case=case, level=level)
        for k, v in out.items():
            v = np.asarray(v, dtype=float)
            ok = v[np.isfinite(v)]
            row[f"{k}_lo"] = np.quantile(ok, 0.025) if ok.size else np.nan
            row[f"{k}_hi"] = np.quantile(ok, 0.975) if ok.size else np.nan
            row[f"{k}_valid_frac"] = ok.size / n_boot if v.size else np.nan
        return row

    # ----- jackknife ---------------------------------------------------------
    def jackknife_hull(self, health: str, test: str, case: str, level: str, pct: float) -> Dict:
        P, g = self.store.points(health, test, case, level)
        labels = np.unique(g)
        D0 = Geometry.hull_dispersion(P, pct)
        Dj = np.array([Geometry.hull_dispersion(P[g != k], pct) for k in labels])
        n = len(labels)
        Dbar = np.nanmean(Dj)
        se = math.sqrt((n - 1) / n * np.nansum((Dj - Dbar) ** 2))
        return dict(health=health, test=test, case=case, level=level, D_hull=D0,
                    D_hull_jk_bias=(n - 1) * (Dbar - D0), D_hull_jk_se=se,
                    D_hull_jk_min=np.nanmin(Dj), D_hull_jk_max=np.nanmax(Dj))

    # ----- permutation -------------------------------------------------------
    @staticmethod
    def permutation_test(P: np.ndarray, g: np.ndarray, Pb: np.ndarray, gb: np.ndarray,
                         mahalanobis: bool = True) -> Dict[str, float]:
        """Exact permutation test over all relabellings of whole recordings.

        Returns the p-values of S (perm_p) and S_M (perm_p_M), the number of relabellings and
        the mean and 95th percentile of S over the relabellings, i.e. the centroid shift
        expected from the repeatability variation alone (noise floor of S).
        """
        groups = Inference._groups(P, g) + Inference._groups(Pb, gb)
        n_c = len(Inference._groups(P, g))
        st = Inference.relabelled_stats(groups, n_c, mahalanobis=mahalanobis)
        S_obs = Geometry.shift(P, Pb)
        out = dict(perm_p=float(np.mean(st["S"] >= S_obs * (1 - 1e-12) - 1e-300)), n_perm=int(len(st["S"])),
                   S_null_mean=float(np.mean(st["S"])), S_null_q95=float(np.quantile(st["S"], 0.95)))
        if mahalanobis:
            SM_obs = Geometry.mahalanobis_shift(P, Pb)
            v = st["S_M"]
            out["perm_p_M"] = (float(np.mean(v[np.isfinite(v)] >= SM_obs * (1 - 1e-12)))
                               if np.isfinite(SM_obs) and np.isfinite(v).any() else np.nan)
        return out

    @staticmethod
    def permutation_pvalue(P: np.ndarray, g: np.ndarray, Pb: np.ndarray, gb: np.ndarray) -> Tuple[float, int]:
        """Exact permutation p-value of S over all relabellings of whole recordings."""
        r = Inference.permutation_test(P, g, Pb, gb, mahalanobis=False)
        return r["perm_p"], r["n_perm"]

    def permutation_cell(self, health: str, test: str, case: str, level: str) -> Dict:
        P, g = self.store.points(health, test, case, level)
        Pb, gb = self.store.points(health, test, "C1", level)
        return dict(health=health, test=test, case=case, level=level, **self.permutation_test(P, g, Pb, gb))

    # ----- all assembly states ----------------------------------------------
    def run(self) -> pd.DataFrame:
        rows = []
        for i, (lv, (h, t, c)) in enumerate(itertools.product(LEVELS, self.store.cells())):
            pct = self.cfg.outlier_pct if lv == "segmented" else 100.0
            row = self.bootstrap_cell(h, t, c, lv, self.cfg.rng(1000 + i))
            row.update({k: v for k, v in self.jackknife_hull(h, t, c, lv, pct).items()
                        if k.startswith("D_hull")})
            if c != "C1":
                row.update({k: v for k, v in self.permutation_cell(h, t, c, lv).items()
                            if k not in ("health", "test", "case", "level")})
            rows.append(row)
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Outlier-screening sensitivity
# ---------------------------------------------------------------------------

class ScreeningSweep:
    """Hull dispersion D_hull of every segmented assembly state for each screening threshold.

    Only D_hull depends on the screening rule; S, D_Sigma, rho_Sigma, the permutation
    test and the task check use all points.
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.mt = MetricTable(cfg, store)

    def run(self) -> pd.DataFrame:
        rows = []
        for pct in self.cfg.sweep_pcts:
            for h, t, c in self.mt.store.cells():
                r = self.mt.cell(h, t, c, "segmented", pct=pct)
                rows.append(dict(health=h, test=t, case=c, pct=pct, D_hull=r["D_hull"]))
        return pd.DataFrame(rows)

    def summary(self, sweep: pd.DataFrame) -> pd.DataFrame:
        """Per threshold: change of D_hull relative to its value at the reference threshold (85 %)."""
        ref = sweep[sweep.pct == self.cfg.outlier_pct].set_index(["health", "test", "case"])
        out = []
        for pct, sub in sweep.groupby("pct"):
            s = sub.set_index(["health", "test", "case"])
            rel = (s.D_hull / ref.D_hull - 1.0) * 100.0
            out.append(dict(pct=pct,
                            D_hull_change_median_pct=float(np.nanmedian(rel)),
                            D_hull_change_max_abs_pct=float(np.nanmax(np.abs(rel))),
                            n_assembly_states=int(rel.notna().sum())))
        return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# ISO 5725 style variance components
# ---------------------------------------------------------------------------

class VarianceComponents:
    """Balanced nested random-effects model, method of moments (ANOVA estimators).

    Full-signal model (one value per recording):
        y = mu + test + assembly(test) + recording(assembly)
    Segmented model (one value per 1 s segment):
        y = mu + test + assembly(test) + recording(assembly) + segment(recording)

    'assembly' is one intervention case within one test session (a distinct assembly
    state). Repeatability s_r is the recording-to-recording standard deviation within
    an assembly state; the intermediate precision standard deviation s_I adds the assembly
    and test-session components. All sessions used the same laboratory, operator and
    equipment, so in ISO 5725-3 terms this is intermediate precision, not reproducibility
    (which requires different laboratories). Negative component estimates are set to zero
    (reported in the table).
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store

    @staticmethod
    def nested_anova(y: np.ndarray) -> Tuple[List[float], List[float]]:
        """y has shape (a, b, c[, d]) for a balanced nested design.

        Returns (mean squares from top to bottom level, variance components top to bottom).
        """
        shape = y.shape
        k = y.ndim
        means = [y]
        for ax in range(k - 1, 0, -1):
            means.insert(0, means[0].mean(axis=ax))
        # means[i] has shape shape[:i+1]; grand mean
        grand = y.mean()
        ms = []
        for lvl in range(k):
            m = means[lvl]
            parent = grand if lvl == 0 else means[lvl - 1][(...,) + (None,)]
            reps = int(np.prod(shape[lvl + 1:]))
            ss = reps * np.sum((m - parent) ** 2)
            df = int(np.prod(shape[:lvl])) * (shape[lvl] - 1)
            ms.append(ss / df)
        comps = [0.0] * k
        comps[k - 1] = ms[k - 1]
        for lvl in range(k - 2, -1, -1):
            reps = int(np.prod(shape[lvl + 1:]))
            comps[lvl] = (ms[lvl] - ms[lvl + 1]) / reps
        return ms, comps

    def _array(self, health: str, feature: str, level: str) -> np.ndarray:
        df = self.store.table(level)
        sub = df[df.health == health]
        keys = ["test", "case", "recording"] + (["segment"] if level == "segmented" else [])
        sub = sub.sort_values(keys)
        dims = [len(TESTS), len(CASES), self.cfg.n_recordings] + ([self.cfg.n_segments] if level == "segmented" else [])
        return sub[feature].to_numpy(dtype=float).reshape(dims)

    def run(self) -> pd.DataFrame:
        rows = []
        for level in LEVELS:
            names = ["test", "assembly", "recording"] + (["segment"] if level == "segmented" else [])
            for h in HEALTH_STATES:
                for feat in ("A1", "A2"):
                    y = self._array(h, feat, level)
                    ms, comps = self.nested_anova(y)
                    neg = [n for n, c in zip(names, comps) if c < 0]
                    comps = [max(c, 0.0) for c in comps]
                    var = dict(zip(names, comps))
                    total = sum(comps)
                    s_r2 = var["recording"] + var.get("segment", 0.0)
                    s_I2 = s_r2 + var["assembly"] + var["test"]
                    row = dict(level=level, health=h, feature=feat, mean=float(y.mean()),
                               **{f"var_{n}": var[n] for n in names},
                               s_r=math.sqrt(s_r2), s_I=math.sqrt(s_I2),
                               ratio_sI_sr=math.sqrt(s_I2 / s_r2) if s_r2 > 0 else np.nan,
                               ICC_assembly=var["assembly"] / total if total > 0 else np.nan,
                               ICC_test=var["test"] / total if total > 0 else np.nan,
                               negative_set_to_zero=",".join(neg))
                    if level == "segmented":
                        # correlation of the segments of one recording
                        within = var["recording"] + var["segment"]
                        icc_rec = var["recording"] / within if within > 0 else np.nan
                        m = self.cfg.n_segments
                        row.update(ICC_segments_in_recording=icc_rec,
                                   n_eff_per_assembly=(self.cfg.n_recordings * m) / (1 + (m - 1) * icc_rec))
                    rows.append(row)
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Global test of the assembly-state and test-session effects
# ---------------------------------------------------------------------------

class GlobalTest:
    """F-tests of the balanced nested random-effects model used for the variance components.

    For each health state, feature and signal length:

        assembly effect   F_A = MS_assembly / MS_recording      H0: sigma_A^2 = 0
                          (the interventions within a session do not change the feature)
        session effect    F_T = MS_test / MS_assembly            H0: sigma_T^2 = 0
        recording effect  F_W = MS_recording / MS_segment        H0: sigma_W^2 = 0 (segmented only;
                          the segments of a recording are no more alike than segments of
                          different recordings of the same assembly state)

    The recording is the error term of the assembly effect in both representations, so the
    segmented test is not inflated by treating segments as independent repetitions.
    The p-values follow from the F distribution (normal random effects). A permutation version
    is also given: recordings are relabelled among the assembly states of the same session
    (assembly effect), and whole assembly states among the sessions (session effect).
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store
        self.vc = VarianceComponents(cfg, store)

    @staticmethod
    def f_tests(y: np.ndarray) -> Dict[str, float]:
        from scipy.stats import f as f_dist
        ms, _ = VarianceComponents.nested_anova(y)
        a, b, c = y.shape[:3]
        df_T, df_A, df_W = a - 1, a * (b - 1), a * b * (c - 1)
        out = dict(F_assembly=ms[1] / ms[2], df_assembly=(df_A, df_W),
                   F_test=ms[0] / ms[1], df_test=(df_T, df_A))
        out["p_assembly"] = float(f_dist.sf(out["F_assembly"], df_A, df_W))
        out["p_test"] = float(f_dist.sf(out["F_test"], df_T, df_A))
        if y.ndim == 4:
            d = y.shape[3]
            df_S = a * b * c * (d - 1)
            out.update(F_recording=ms[2] / ms[3], df_recording=(df_W, df_S),
                       p_recording=float(f_dist.sf(ms[2] / ms[3], df_W, df_S)))
        return out

    @staticmethod
    def _perm_assembly(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Relabel the recordings (with their segments) among the assembly states of each session."""
        a, b, c = y.shape[:3]
        z = y.reshape((a, b * c) + y.shape[3:])
        idx = np.argsort(rng.random((a, b * c)), axis=1)
        z = np.take_along_axis(z, idx.reshape((a, b * c) + (1,) * (y.ndim - 3)), axis=1)
        return z.reshape(y.shape)

    @staticmethod
    def _perm_test(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Relabel whole assembly states among the test sessions."""
        a, b = y.shape[:2]
        z = y.reshape((a * b,) + y.shape[2:])
        return z[rng.permutation(a * b)].reshape(y.shape)

    def run(self, n_perm: Optional[int] = None) -> pd.DataFrame:
        n_perm = n_perm or self.cfg.n_perm_global
        rows = []
        for i, (level, h, feat) in enumerate(itertools.product(LEVELS, HEALTH_STATES, ("A1", "A2"))):
            y = self.vc._array(h, feat, level)
            obs = self.f_tests(y)
            rng = self.cfg.rng(11000 + i)
            fa = np.array([self.f_tests(self._perm_assembly(y, rng))["F_assembly"] for _ in range(n_perm)])
            ft = np.array([self.f_tests(self._perm_test(y, rng))["F_test"] for _ in range(n_perm)])
            row = dict(level=level, health=h, feature=feat,
                       F_assembly=obs["F_assembly"], df_assembly=f"{obs['df_assembly'][0]}, {obs['df_assembly'][1]}",
                       p_assembly=obs["p_assembly"],
                       p_assembly_perm=(1 + np.sum(fa >= obs["F_assembly"])) / (n_perm + 1),
                       F_test=obs["F_test"], df_test=f"{obs['df_test'][0]}, {obs['df_test'][1]}",
                       p_test=obs["p_test"],
                       p_test_perm=(1 + np.sum(ft >= obs["F_test"])) / (n_perm + 1))
            if "F_recording" in obs:
                row.update(F_recording=obs["F_recording"],
                           df_recording=f"{obs['df_recording'][0]}, {obs['df_recording'][1]}",
                           p_recording=obs["p_recording"])
            rows.append(row)
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Task check: separation between health states vs range within each health state
# ---------------------------------------------------------------------------

class TaskCheck:
    """Separation Delta between the health states and range delta within each health state.

    Every assembly state (test session, case) is represented by its centroid. Any healthy
    assembly state could be met with any damaged assembly state in practice, so all
    16 x 16 healthy-damaged pairs and all 120 pairs within a health state are used:

        Delta           distance between a healthy and a damaged centroid
        delta_healthy   distance between two healthy centroids
        delta_damaged   distance between two damaged centroids

    Three summaries are given for each: the conservative pair (smallest Delta, largest delta),
    the median and the mean over all pairs. The conservative ratio is the decision rule; the
    median and mean ratios show how conservative it is.

    Delta must match the task. For fault detection the classes are healthy and damaged, so
    Delta / delta_healthy is the task check: negligible if its bootstrap interval lies above
    one, ambiguous if it contains one, influential if it lies below one. A task within the
    damaged state, such as severity estimation, would need the separation between severity
    levels, which this dataset (one fault size) does not contain. Delta / delta_damaged is
    therefore reported only as a sensitivity indicator (spread of the damaged assembly states
    relative to the healthy-to-damaged separation), not as a task check.
    """

    SUMMARIES = ("min_max", "median", "mean")

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store

    def centroids(self, level: str, rng: Optional[np.random.Generator] = None) -> Dict[str, np.ndarray]:
        out = {}
        for h in HEALTH_STATES:
            cs = []
            for t in TESTS:
                for c in CASES:
                    P, g = self.store.points(h, t, c, level)
                    if rng is not None:  # resample whole recordings
                        G = Inference._groups(P, g)
                        P = np.vstack([G[i] for i in rng.integers(0, len(G), len(G))])
                    cs.append(P.mean(axis=0))
            out[h] = np.array(cs)
        return out

    @staticmethod
    def _stats(cent: Dict[str, np.ndarray]) -> Dict[str, float]:
        H, D = cent["healthy"], cent["damaged"]
        between = np.linalg.norm(H[:, None, :] - D[None, :, :], axis=2).ravel()

        def within(X):
            d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
            return d[np.triu_indices(len(X), 1)]

        wh, wd = within(H), within(D)
        out = dict(Delta=between.min(), Delta_median=np.median(between), Delta_mean=between.mean(),
                   between_max=between.max(),
                   delta_healthy=wh.max(), delta_healthy_median=np.median(wh), delta_healthy_mean=wh.mean(),
                   delta_damaged=wd.max(), delta_damaged_median=np.median(wd), delta_damaged_mean=wd.mean())
        for cls in ("healthy", "damaged"):
            out[f"Delta_over_delta_{cls}"] = out["Delta"] / out[f"delta_{cls}"]
            out[f"Delta_over_delta_{cls}_median"] = out["Delta_median"] / out[f"delta_{cls}_median"]
            out[f"Delta_over_delta_{cls}_mean"] = out["Delta_mean"] / out[f"delta_{cls}_mean"]
        return out

    @staticmethod
    def role(quantity: str) -> str:
        if quantity.startswith("Delta_over_delta_healthy"):
            return "task check: fault detection"
        if quantity.startswith("Delta_over_delta_damaged"):
            return "sensitivity indicator: within damaged state (no severity separation available)"
        return "component"

    @staticmethod
    def verdict(quantity: str, lo: float, hi: float) -> str:
        if not quantity.startswith("Delta_over_delta_healthy"):
            return ""
        if lo > 1:
            return "negligible"
        if hi < 1:
            return "influential"
        return "ambiguous"

    def run(self, n_boot: Optional[int] = None) -> pd.DataFrame:
        n_boot = n_boot or self.cfg.n_boot
        rows = []
        for j, level in enumerate(LEVELS):
            est = self._stats(self.centroids(level))
            rng = self.cfg.rng(5000 + j)
            boots = pd.DataFrame([self._stats(self.centroids(level, rng)) for _ in range(n_boot)])
            for k, v in est.items():
                lo, hi = boots[k].quantile(0.025), boots[k].quantile(0.975)
                rows.append(dict(level=level, quantity=k, estimate=v, boot_lo=lo, boot_hi=hi,
                                 role=self.role(k), verdict=self.verdict(k, lo, hi)))
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Small-sample issues (five recordings per assembly state)
# ---------------------------------------------------------------------------

class SmallSampleCheck:
    """Consequences of having only five recordings per assembly state.

    * Multiple comparisons: Holm (family-wise error) and Benjamini-Hochberg (false discovery
      rate) adjusted permutation p-values, over all 48 comparisons and within each family of
      12 (health state x signal length). With 252 relabellings the smallest attainable
      p-value is 2/252, which is larger than the Bonferroni/Holm threshold alpha/48.
    * Chance detections: the number of comparisons expected below alpha if no intervention
      had any effect (alpha x number of tests).
    * Noise floor of S: the mean of S over all relabellings, i.e. the centroid shift that the
      repeatability variation alone produces with five recordings per set, and the
      small-sample corrected shift S_c = sqrt(max(S^2 - tr(V_case + V_base), 0)), where V is
      the covariance of the recording means divided by the number of recordings.
    * Bias of D_Sigma: for n independent Gaussian points in d dimensions,
      E[D_Sigma_hat] / D_Sigma = prod_{i=1..d} E[(chi2_{n-i})^(1/(2d))] / (n - 1)^(1/2)
      (0.83 for n = 5 and 0.987 for n = 50 when d = 2).
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store

    @staticmethod
    def dsigma_bias_factor(n: int, d: int = 2) -> float:
        """E[D_Sigma_hat] / D_Sigma for n independent Gaussian points in d dimensions."""
        from scipy.special import gammaln
        s = 1.0 / (2 * d)
        log_e = sum(s * math.log(2.0) + gammaln((n - i) / 2 + s) - gammaln((n - i) / 2) for i in range(1, d + 1))
        return float(math.exp(log_e) / math.sqrt(n - 1))

    @staticmethod
    def holm(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        m = len(p)
        order = np.argsort(p)
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            adj[i] = min(running, 1.0)
        return adj

    @staticmethod
    def bh(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        m = len(p)
        order = np.argsort(p)[::-1]
        adj = np.empty(m)
        running = 1.0
        for k, i in enumerate(order):
            rank = m - k
            running = min(running, p[i] * m / rank)
            adj[i] = running
        return adj

    def corrected_shift(self, health: str, test: str, case: str, level: str) -> float:
        P, g = self.store.points(health, test, case, level)
        Pb, gb = self.store.points(health, test, "C1", level)
        Rc = np.array([G.mean(axis=0) for G in Inference._groups(P, g)])
        Rb = np.array([G.mean(axis=0) for G in Inference._groups(Pb, gb)])
        V = np.cov(Rc, rowvar=False) / len(Rc) + np.cov(Rb, rowvar=False) / len(Rb)
        S = Geometry.shift(P, Pb)
        return float(math.sqrt(max(S ** 2 - np.trace(V), 0.0)))

    def run(self, metrics: pd.DataFrame, inference: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        keys = ["health", "test", "case", "level"]
        df = (metrics[metrics.case != "C1"][keys + ["S", "S_M", "rho_sigma"]]
              .merge(inference[inference.case != "C1"][keys + ["perm_p", "perm_p_M", "S_null_mean", "S_null_q95",
                                                               "n_perm"]], on=keys))
        df["S_over_null_mean"] = df.S / df.S_null_mean
        df["S_corrected"] = [self.corrected_shift(h, t, c, lv) for h, t, c, lv in df[keys].itertuples(index=False)]
        df["p_holm_all"] = self.holm(df.perm_p.to_numpy())
        df["p_bh_all"] = self.bh(df.perm_p.to_numpy())
        df["p_holm_family"] = np.nan
        df["p_bh_family"] = np.nan
        for _, idx in df.groupby(["health", "level"]).groups.items():
            df.loc[idx, "p_holm_family"] = self.holm(df.loc[idx, "perm_p"].to_numpy())
            df.loc[idx, "p_bh_family"] = self.bh(df.loc[idx, "perm_p"].to_numpy())
        a = self.cfg.alpha
        n = len(df)
        n_perm = int(df.n_perm.iloc[0])
        summary = pd.DataFrame([
            dict(item="number of comparisons", value=n),
            dict(item=f"detected, permutation p < {a}", value=int((df.perm_p < a).sum())),
            dict(item=f"expected by chance if no intervention had an effect ({a} x {n})", value=a * n),
            dict(item="smallest attainable p-value (2 / number of relabellings)", value=2 / n_perm),
            dict(item=f"Bonferroni / first Holm threshold over all comparisons ({a} / {n})", value=a / n),
            dict(item=f"detected after Holm, all {n}", value=int((df.p_holm_all < a).sum())),
            dict(item=f"detected after Benjamini-Hochberg, all {n}", value=int((df.p_bh_all < a).sum())),
            dict(item="detected after Holm, within each family of 12", value=int((df.p_holm_family < a).sum())),
            dict(item="detected after Benjamini-Hochberg, within each family of 12",
                 value=int((df.p_bh_family < a).sum())),
            dict(item="E[D_Sigma_hat]/D_Sigma, n = 5 (Gaussian)", value=self.dsigma_bias_factor(5)),
            dict(item="E[D_Sigma_hat]/D_Sigma, n = 50 independent (Gaussian)", value=self.dsigma_bias_factor(50)),
        ])
        return df, summary


# ---------------------------------------------------------------------------
# Correlation of the segments within a recording
# ---------------------------------------------------------------------------

class SegmentDependence:
    """The ten 1 s segments of a recording share the same assembly and the same recording, so
    they are correlated. For each assembly state and feature, the intraclass correlation of
    the segments within a recording (one-way ANOVA, 5 recordings x 10 segments) gives the
    effective number of independent points

        n_eff = N / (1 + (m - 1) ICC),   N = 50 points, m = 10 segments per recording,

    which lies between 5 (ICC = 1, segments add no information) and 50 (ICC = 0).
    Negative ICC estimates are set to zero.
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store

    @staticmethod
    def icc_oneway(Y: np.ndarray) -> float:
        """Y has shape (n_recordings, m_segments)."""
        k, m = Y.shape
        gm = Y.mean()
        rm = Y.mean(axis=1)
        msb = m * np.sum((rm - gm) ** 2) / (k - 1)
        msw = np.sum((Y - rm[:, None]) ** 2) / (k * (m - 1))
        return float((msb - msw) / (msb + (m - 1) * msw))

    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        m = self.cfg.n_segments
        rows = []
        for h, t, c in self.store.cells():
            P, g = self.store.points(h, t, c, "segmented")
            for j, feat in enumerate(("A1", "A2")):
                Y = np.array([P[g == r, j] for r in np.unique(g)])
                icc = self.icc_oneway(Y)
                icc0 = min(max(icc, 0.0), 1.0)
                rows.append(dict(health=h, test=t, case=c, feature=feat, ICC=icc,
                                 n_eff=Y.size / (1 + (m - 1) * icc0)))
        df = pd.DataFrame(rows)
        summ = (df.groupby(["health", "feature"])
                .agg(ICC_median=("ICC", "median"), ICC_min=("ICC", "min"), ICC_max=("ICC", "max"),
                     n_eff_median=("n_eff", "median"), n_eff_min=("n_eff", "min"), n_eff_max=("n_eff", "max"))
                .reset_index())
        return df, summ


# ---------------------------------------------------------------------------
# Full-signal vs segmented dispersion (sample-size effect)
# ---------------------------------------------------------------------------

class SampleSizeCheck:
    """How much of the full vs segmented dispersion gap is sample size and how much is real.

    * ratio_hull  = D_hull(segmented) / D_hull(full)  : sample size + genuine difference
    * ratio_sigma = D_Sigma(segmented) / D_Sigma(full): much less dependent on n than the
      hull ratio, but D_Sigma is biased low at n = 5 (about 0.83 of the true value for
      Gaussian points, against about 0.987 at n = 50); ratio_sigma_bias_corrected divides
      each D_Sigma by its Gaussian bias factor (SmallSampleCheck.dsigma_bias_factor). The
      segments are correlated, so the factor for n = 50 is a lower bound of the correction.
    * subsampling: D_hull of 5 points drawn at random from the segmented set (no
      screening, like the 5 full-signal points), compared with D_hull(full).
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store

    def run(self, n_sub: int = 2000) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, str], np.ndarray]]:
        rows, draws = [], {}
        for i, (h, t, c) in enumerate(self.store.cells()):
            Pf, _ = self.store.points(h, t, c, "full")
            Ps, _ = self.store.points(h, t, c, "segmented")
            rng = self.cfg.rng(8000 + i)
            sub = np.array([Geometry.hull_dispersion(Ps[rng.choice(len(Ps), len(Pf), replace=False)])
                            for _ in range(n_sub)])
            draws[(h, t, c)] = sub
            Dh_f, Dh_s = Geometry.hull_dispersion(Pf), Geometry.hull_dispersion(Ps, self.cfg.outlier_pct)
            Ds_f, Ds_s = Geometry.cov_dispersion(Pf), Geometry.cov_dispersion(Ps)
            rows.append(dict(health=h, test=t, case=c,
                             D_hull_full=Dh_f, D_hull_seg=Dh_s, D_sigma_full=Ds_f, D_sigma_seg=Ds_s,
                             ratio_hull=Dh_s / Dh_f, ratio_sigma=Ds_s / Ds_f,
                             ratio_sigma_bias_corrected=(Ds_s / SmallSampleCheck.dsigma_bias_factor(len(Ps)))
                             / (Ds_f / SmallSampleCheck.dsigma_bias_factor(len(Pf))),
                             sub5_median=np.nanmedian(sub), sub5_lo=np.nanquantile(sub, 0.025),
                             sub5_hi=np.nanquantile(sub, 0.975),
                             full_D_percentile_in_sub5=float(np.nanmean(sub <= Dh_f) * 100)))
        return pd.DataFrame(rows), draws


# ---------------------------------------------------------------------------
# Synthetic check of the effect size and the permutation test
# ---------------------------------------------------------------------------

class SyntheticCheck:
    """Two isotropic Gaussian sets (sigma = 1), one shifted by a known amount m along A1.

    run(): independent points. For each m/sigma and set size n, the fraction of trials
    with rho_Sigma > 1 and, for n = 5, the fraction with a permutation p-value below 0.05
    are recorded. m = 0 gives the false-positive rate when there is no intervention effect;
    m > 0 gives the detection rate. The permutation test is checked for n = 5 only because,
    in the case study, it always relabels the five recordings of each case.

    run_clustered(): the segmented representation. Each set has 5 recordings of 10 points;
    a point is a recording effect (variance ICC) plus a segment effect (variance 1 - ICC),
    so the total variance is one and the points of a recording are correlated with
    intraclass correlation ICC. rho_Sigma uses all 50 points and the permutation test
    relabels whole recordings, as in the case study. ICC = 0 reproduces 50 independent points.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def run(self, shifts: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0),
            sizes: Sequence[int] = (5, 50), n_rep: int = 1000) -> pd.DataFrame:
        rows = []
        for n in sizes:
            rng = self.cfg.rng(9000 + n)
            for m in shifts:
                rs, pp = [], []
                for _ in range(n_rep):
                    base = rng.normal(0.0, 1.0, (n, 2))
                    case = rng.normal(0.0, 1.0, (n, 2)) + np.array([m, 0.0])
                    S = Geometry.shift(case, base)
                    rs.append(S / Geometry.pooled_cov_dispersion(case, base))
                    if n <= 5:
                        g = np.arange(n)
                        pp.append(Inference.permutation_pvalue(case, g, base, g + n)[0])
                rs = np.asarray(rs)
                rows.append(dict(n_per_case=n, m_over_sigma=m,
                                 P_rho_sigma_gt_1=float(np.nanmean(rs > 1)),
                                 P_perm_p_lt_005=float(np.mean(np.asarray(pp) < 0.05)) if pp else np.nan))
        return pd.DataFrame(rows)

    @staticmethod
    def clustered_set(rng: np.random.Generator, n_rec: int, m_seg: int, icc: float) -> Tuple[np.ndarray, np.ndarray]:
        rec = rng.normal(0.0, math.sqrt(icc), (n_rec, 1, 2))
        seg = rng.normal(0.0, math.sqrt(1.0 - icc), (n_rec, m_seg, 2))
        P = (rec + seg).reshape(n_rec * m_seg, 2)
        return P, np.repeat(np.arange(n_rec), m_seg)

    def run_clustered(self, iccs: Sequence[float], shifts: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0),
                      n_rec: int = 5, m_seg: int = 10, n_rep: int = 1000) -> pd.DataFrame:
        rows = []
        for i, icc in enumerate(iccs):
            rng = self.cfg.rng(9500 + i)
            for m in shifts:
                rs, pp = [], []
                for _ in range(n_rep):
                    base, gb = self.clustered_set(rng, n_rec, m_seg, icc)
                    case, gc = self.clustered_set(rng, n_rec, m_seg, icc)
                    case = case + np.array([m, 0.0])
                    S = Geometry.shift(case, base)
                    rs.append(S / Geometry.pooled_cov_dispersion(case, base))
                    pp.append(Inference.permutation_pvalue(case, gc, base, gb + n_rec)[0])
                rows.append(dict(icc=icc, n_recordings=n_rec, segments_per_recording=m_seg, m_over_sigma=m,
                                 n_eff=n_rec * m_seg / (1 + (m_seg - 1) * icc),
                                 P_rho_sigma_gt_1=float(np.nanmean(np.asarray(rs) > 1)),
                                 P_perm_p_lt_005=float(np.mean(np.asarray(pp) < 0.05))))
        return pd.DataFrame(rows)

    @staticmethod
    def _perm_stats(Z: np.ndarray, M: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """S and S_M for every relabelling in M (rows of 0/1 with n ones; 1 = intervention set)."""
        mc = M @ Z / n
        mb = (1 - M) @ Z / n
        d = mc - mb
        S = np.linalg.norm(d, axis=1)
        cov = {}
        for name, W, mu in (("c", M, mc), ("b", 1 - M, mb)):
            sxx = (W @ (Z[:, 0] ** 2) - n * mu[:, 0] ** 2) / (n - 1)
            syy = (W @ (Z[:, 1] ** 2) - n * mu[:, 1] ** 2) / (n - 1)
            sxy = (W @ (Z[:, 0] * Z[:, 1]) - n * mu[:, 0] * mu[:, 1]) / (n - 1)
            cov[name] = (sxx, syy, sxy)
        a = 0.5 * (cov["c"][0] + cov["b"][0])
        b = 0.5 * (cov["c"][1] + cov["b"][1])
        c = 0.5 * (cov["c"][2] + cov["b"][2])
        det = a * b - c ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            q = (b * d[:, 0] ** 2 - 2 * c * d[:, 0] * d[:, 1] + a * d[:, 1] ** 2) / det
        SM = np.sqrt(np.where(det > 0, q, np.nan))
        return S, SM

    def run_elongated(self, aspect: float = 4.9, sizes: Sequence[int] = (5, 10), shift: float = 1.5,
                      n_rep: Sequence[int] = (1000, 500), n_perm: int = 999) -> pd.DataFrame:
        """Synthetic check with elongated clouds (ratio aspect of the standard deviations along the
        two axes, same geometric-mean spread as the isotropic check, D_Sigma = 1).

        For each set size, the fraction of trials with rho_Sigma > 1 and the detection rate of the
        permutation test with S and with the Mahalanobis shift S_M as test statistic are recorded,
        with no shift and with a shift of `shift` standard deviations along the long and the short
        axis. The test is exact for n = 5 (252 relabellings) and uses n_perm random relabellings
        otherwise. The isotropic case (aspect = 1) is included for comparison.
        """
        rows = []
        for spread, asp in (("isotropic", 1.0), ("elongated", aspect)):
            s1, s2 = math.sqrt(asp), 1.0 / math.sqrt(asp)
            for i, (n, reps) in enumerate(zip(sizes, n_rep)):
                rng = self.cfg.rng(9800 + 10 * i + (asp != 1.0))
                if math.comb(2 * n, n) <= 20000:
                    combos = list(itertools.combinations(range(2 * n), n))
                    M = np.zeros((len(combos), 2 * n))
                    for r, cmb in enumerate(combos):
                        M[r, list(cmb)] = 1.0
                    exact = True
                else:
                    M = None
                    exact = False
                for label, v in (("no shift", np.zeros(2)), ("long axis", np.array([shift * s1, 0.0])),
                                 ("short axis", np.array([0.0, shift * s2]))):
                    if spread == "isotropic" and label == "short axis":
                        continue
                    rho_gt1 = det_S = det_SM = 0
                    for _ in range(reps):
                        base = rng.normal(size=(n, 2)) * [s1, s2]
                        case = rng.normal(size=(n, 2)) * [s1, s2] + v
                        S_obs = Geometry.shift(case, base)
                        rho_gt1 += S_obs / Geometry.pooled_cov_dispersion(case, base) > 1
                        Z = np.vstack([case, base])
                        if exact:
                            Mr = M
                        else:
                            Mr = np.zeros((n_perm, 2 * n))
                            idx = np.argsort(rng.random((n_perm, 2 * n)), axis=1)[:, :n]
                            np.put_along_axis(Mr, idx, 1.0, axis=1)
                        S_p, SM_p = self._perm_stats(Z, Mr, n)
                        SM_obs = self._perm_stats(Z, np.r_[np.ones(n), np.zeros(n)][None, :], n)[1][0]
                        if exact:
                            p_S = np.mean(S_p >= S_obs * (1 - 1e-12))
                            p_SM = np.mean(SM_p >= SM_obs * (1 - 1e-12))
                        else:
                            p_S = (1 + np.sum(S_p >= S_obs * (1 - 1e-12))) / (1 + n_perm)
                            p_SM = (1 + np.sum(SM_p >= SM_obs * (1 - 1e-12))) / (1 + n_perm)
                        det_S += p_S < self.cfg.alpha
                        det_SM += p_SM < self.cfg.alpha
                    rows.append(dict(spread=spread, sd_ratio=asp, n_recordings=n, shift=label,
                                     shift_sd=0.0 if label == "no shift" else shift, exact=exact, n_rep=reps,
                                     P_rho_sigma_gt_1=rho_gt1 / reps, P_detect_S=det_S / reps,
                                     P_detect_S_M=det_SM / reps))
        return pd.DataFrame(rows)

    def run_power(self, sizes: Sequence[int] = (5, 8, 10, 15, 20), shifts: Sequence[float] = (1.0, 1.5, 2.0),
                  n_rep: int = 1000, n_perm: int = 999, exact_max: int = 20000) -> pd.DataFrame:
        """Detection rate of the permutation test of S against the number of recordings n per set.

        Two isotropic Gaussian sets (sigma = 1, one point per recording), the second shifted by m
        along the first feature. The test is exact (all relabellings) when C(2n, n) <= exact_max,
        and otherwise uses n_perm random relabellings with p = (1 + #{S* >= S}) / (1 + n_perm).
        Used for the design guidance on the number of recordings per assembly state.
        """
        rows = []
        for i, n in enumerate(sizes):
            rng = self.cfg.rng(9700 + i)
            exact = math.comb(2 * n, n) <= exact_max
            for m in shifts:
                hits = 0
                for _ in range(n_rep):
                    base = rng.normal(0.0, 1.0, (n, 2))
                    case = rng.normal(0.0, 1.0, (n, 2)) + np.array([m, 0.0])
                    if exact:
                        g = np.arange(n)
                        p = Inference.permutation_pvalue(case, g, base, g + n)[0]
                    else:
                        Z = np.vstack([case, base])
                        s_obs = Geometry.shift(case, base)
                        idx = np.argsort(rng.random((n_perm, 2 * n)), axis=1)
                        Zp = Z[idx]
                        s = np.linalg.norm(Zp[:, :n].mean(axis=1) - Zp[:, n:].mean(axis=1), axis=1)
                        p = (1 + np.sum(s >= s_obs * (1 - 1e-12))) / (1 + n_perm)
                    hits += p < self.cfg.alpha
                rows.append(dict(n_recordings=n, m_over_sigma=m, exact=exact, P_detect=hits / n_rep))
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Checks of the design assumptions and of how much single sessions drive the results
# ---------------------------------------------------------------------------

class DesignChecks:
    """Additional checks computed from the feature tables (no new measurements).

    * leave_one_session_out: variance components, global F-tests and task-check ratios with one
      test session left out at a time (how much a single session drives the results)
    * task_check_pairs: the assembly states that set Delta and the damaged pairs further apart than Delta
    * crossed_case_effect: the same four cases were used in every session, so the case main effect
      is tested against the session x case interaction (F with 3 and 9 degrees of freedom on the
      16 assembly-state means); a non-significant result supports treating the assembly states as
      random effects nested in the sessions
    * recording_order_drift: slope of each feature over R1 to R5 within every assembly state
      (full signals), in % of the assembly-state mean per recording, tested against zero
    * signal_power: global test, variance components and change relative to C1 of the mean square
      RMS^2 itself
    * observation_separation: smallest damaged against largest healthy value of every feature and
      every recording or segment
    * detections_by_case: detected interventions per case, counting each intervention once
    * damaged_spread: delta_damaged and the largest distance within one session, relative to the
      mean damaged A1
    * new_session_vs_c4: centroid distance between the C1 states of two sessions against S(C4)
    * session_means: mean of each feature in every test session
    * band_edges: selected peaks within one FFT bin of the edge of their search band
    * screening_removed: points removed by the hull screening rule in every segmented set
    """

    def __init__(self, cfg: Config, store: FeatureStore):
        self.cfg = cfg
        self.store = store
        self.vc = VarianceComponents(cfg, store)

    # ----- helpers -----------------------------------------------------------
    def _centroids(self, level: str, health: str, tests: Sequence[str] = TESTS) -> Tuple[np.ndarray, List[str]]:
        cent, labels = [], []
        for t in tests:
            for c in CASES:
                P, _ = self.store.points(health, t, c, level)
                cent.append(P.mean(axis=0))
                labels.append(f"{t}-{c}")
        return np.array(cent), labels

    @staticmethod
    def _pairwise(X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
        Y = X if Y is None else Y
        return np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2)

    @staticmethod
    def _vc_summary(y: np.ndarray) -> Dict[str, float]:
        ms, comps = VarianceComponents.nested_anova(y)
        comps = [max(c, 0.0) for c in comps]
        s_r2 = sum(comps[2:])
        total = sum(comps)
        out = dict(ratio_sI_sr=math.sqrt(total / s_r2) if s_r2 > 0 else np.nan,
                   ICC_assembly=comps[1] / total if total > 0 else np.nan,
                   ICC_test=comps[0] / total if total > 0 else np.nan)
        f = GlobalTest.f_tests(y)
        out.update(p_assembly=f["p_assembly"], p_test=f["p_test"])
        return out

    # ----- checks ------------------------------------------------------------
    def leave_one_session_out(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        rows_vc, rows_tc = [], []
        for left_out in (None,) + TESTS:
            keep = [i for i, t in enumerate(TESTS) if t != left_out]
            tests = [TESTS[i] for i in keep]
            for level in LEVELS:
                for h in HEALTH_STATES:
                    for feat in ("A1", "A2"):
                        y = self.vc._array(h, feat, level)[keep]
                        rows_vc.append(dict(left_out=left_out or "none", level=level, health=h, feature=feat,
                                            **self._vc_summary(y)))
                H, _ = self._centroids(level, "healthy", tests)
                D, _ = self._centroids(level, "damaged", tests)
                iu = np.triu_indices(len(H), 1)
                Delta = self._pairwise(H, D).min()
                dh, dd = self._pairwise(H)[iu].max(), self._pairwise(D)[iu].max()
                rows_tc.append(dict(left_out=left_out or "none", level=level, Delta=Delta, delta_healthy=dh,
                                    delta_damaged=dd, Delta_over_delta_healthy=Delta / dh,
                                    Delta_over_delta_damaged=Delta / dd))
        return pd.DataFrame(rows_vc), pd.DataFrame(rows_tc)

    def task_check_pairs(self) -> pd.DataFrame:
        rows = []
        for level in LEVELS:
            H, lab = self._centroids(level, "healthy")
            D, _ = self._centroids(level, "damaged")
            B = self._pairwise(H, D)
            i, j = np.unravel_index(B.argmin(), B.shape)
            Delta = B[i, j]
            W = self._pairwise(D)
            iu = np.triu_indices(len(D), 1)
            far = [(lab[a], lab[b]) for a, b in zip(*iu) if W[a, b] > Delta]
            states = pd.Series([s for p in far for s in p]).value_counts()
            top = states.index[0] if len(states) else ""
            rows.append(dict(level=level, Delta=Delta, Delta_healthy_state=lab[i], Delta_damaged_state=lab[j],
                             n_damaged_pairs=len(iu[0]), n_pairs_above_Delta=len(far),
                             n_pairs_above_Delta_different_sessions=sum(a[:2] != b[:2] for a, b in far),
                             most_frequent_state=top, n_pairs_with_most_frequent_state=int(states.iloc[0]) if top else 0,
                             n_pairs_with_session_of_Delta_state=sum(lab[j][:2] in (a[:2], b[:2]) for a, b in far),
                             damaged_A1_C1_of_that_session=D[lab.index(lab[j][:2] + "-C1"), 0],
                             damaged_A1_of_Delta_state=D[j, 0]))
        return pd.DataFrame(rows)

    def crossed_case_effect(self) -> pd.DataFrame:
        from scipy.stats import f as f_dist
        rows = []
        for level in LEVELS:
            for h in HEALTH_STATES:
                for feat in ("A1", "A2", "rms2"):
                    g = self.vc._array(h, feat, level)
                    g = g.reshape(g.shape[0], g.shape[1], -1).mean(axis=2)     # 4 x 4 assembly-state means
                    a, b = g.shape
                    gm = g.mean()
                    ss_case = a * np.sum((g.mean(axis=0) - gm) ** 2)
                    ss_int = np.sum((g - g.mean(axis=1, keepdims=True) - g.mean(axis=0, keepdims=True) + gm) ** 2)
                    df_c, df_i = b - 1, (a - 1) * (b - 1)
                    F = (ss_case / df_c) / (ss_int / df_i)
                    rel = g.mean(axis=0) / g.mean(axis=0)[0]
                    rows.append(dict(level=level, health=h, feature=feat, F_case=F, df=f"{df_c}, {df_i}",
                                     p_case=float(f_dist.sf(F, df_c, df_i)),
                                     **{f"mean_{c}_over_C1": r for c, r in zip(CASES[1:], rel[1:])}))
        return pd.DataFrame(rows)

    def recording_order_drift(self) -> pd.DataFrame:
        from scipy.stats import ttest_1samp
        rows = []
        for h in HEALTH_STATES:
            for feat in ("A1", "A2", "rms2"):
                y = self.vc._array(h, feat, "full")                          # (4, 4, 5)
                r = np.arange(1, y.shape[2] + 1, dtype=float)
                z = (y - y.mean(axis=2, keepdims=True)) / y.mean(axis=2, keepdims=True)
                slopes = np.array([np.polyfit(r, z[i, j], 1)[0] for i in range(y.shape[0]) for j in range(y.shape[1])])
                rows.append(dict(health=h, feature=feat, mean_slope_pct_per_recording=100 * slopes.mean(),
                                 p_ttest=float(ttest_1samp(slopes, 0.0).pvalue), n_states=len(slopes)))
        df = pd.DataFrame(rows)
        df["p_bonferroni"] = np.minimum(df.p_ttest * len(df), 1.0)
        return df

    def signal_power(self, n_perm: int = 2000) -> pd.DataFrame:
        rows = []
        for h in HEALTH_STATES:
            y = self.vc._array(h, "rms2", "full")
            f = GlobalTest.f_tests(y)
            rng = self.cfg.rng(12000 + HEALTH_STATES.index(h))
            fa = np.array([GlobalTest.f_tests(GlobalTest._perm_assembly(y, rng))["F_assembly"] for _ in range(n_perm)])
            ft = np.array([GlobalTest.f_tests(GlobalTest._perm_test(y, rng))["F_test"] for _ in range(n_perm)])
            m = y.mean(axis=2)
            change = (m[:, 1:] / m[:, :1] - 1).ravel()
            rows.append(dict(health=h, mean_rms2=float(y.mean()), **self._vc_summary(y),
                             p_assembly_perm=(1 + np.sum(fa >= f["F_assembly"])) / (n_perm + 1),
                             p_test_perm=(1 + np.sum(ft >= f["F_test"])) / (n_perm + 1),
                             change_vs_C1_min=change.min(), change_vs_C1_max=change.max(),
                             change_vs_C1_median_abs=float(np.median(np.abs(change)))))
        return pd.DataFrame(rows)

    def observation_separation(self) -> pd.DataFrame:
        rows = []
        for level in LEVELS:
            d = self.store.table(level)
            H, D = d[d.health == "healthy"], d[d.health == "damaged"]
            for feat in ("A1", "A2"):
                rows.append(dict(level=level, feature=feat, healthy_max=H[feat].max(), damaged_min=D[feat].min(),
                                 ratio_damaged_min_over_healthy_max=D[feat].min() / H[feat].max(),
                                 n_damaged_below_healthy_max=int((D[feat] <= H[feat].max()).sum()),
                                 n_observations=len(d)))
        return pd.DataFrame(rows)

    def detections_by_case(self, inference: pd.DataFrame) -> pd.DataFrame:
        d = inference[inference.case != "C1"].assign(det=lambda x: x.perm_p < self.cfg.alpha)
        w = d.pivot_table(index=["health", "test", "case"], columns="level", values="det", aggfunc="first")
        rows = []
        for case, g in w.groupby(level="case"):
            rows.append(dict(case=case, interventions=len(g), detected_full=int(g.full.sum()),
                             detected_segmented=int(g.segmented.sum()),
                             detected_either=int((g.full | g.segmented).sum()),
                             detected_both=int((g.full & g.segmented).sum())))
        rows.append(dict(case="all", interventions=len(w), detected_full=int(w.full.sum()),
                         detected_segmented=int(w.segmented.sum()), detected_either=int((w.full | w.segmented).sum()),
                         detected_both=int((w.full & w.segmented).sum())))
        return pd.DataFrame(rows)

    def damaged_spread(self) -> pd.DataFrame:
        rows = []
        for level in LEVELS:
            D, _ = self._centroids(level, "damaged")
            iu = np.triu_indices(len(D), 1)
            W = self._pairwise(D)
            within = max(self._pairwise(D[4 * i:4 * i + 4]).max() for i in range(len(TESTS)))
            mean_a1 = self.store.table(level).query("health == 'damaged'").A1.mean()
            rows.append(dict(level=level, mean_damaged_A1=mean_a1, delta_damaged=W[iu].max(),
                             delta_damaged_over_mean_A1=W[iu].max() / mean_a1,
                             median_distance=float(np.median(W[iu])), largest_within_session=within,
                             largest_within_session_over_mean_A1=within / mean_a1))
        return pd.DataFrame(rows)

    def new_session_vs_c4(self) -> pd.DataFrame:
        rows = []
        for level in LEVELS:
            for h in HEALTH_STATES:
                C, lab = self._centroids(level, h)
                c1 = C[[lab.index(f"{t}-C1") for t in TESTS]]
                c4 = C[[lab.index(f"{t}-C4") for t in TESTS]]
                between = self._pairwise(c1)[np.triu_indices(len(TESTS), 1)]
                s_c4 = np.linalg.norm(c4 - c1, axis=1)
                rows.append(dict(level=level, health=h, median_C1_between_sessions=float(np.median(between)),
                                 median_S_C4=float(np.median(s_c4))))
        return pd.DataFrame(rows)

    def session_means(self) -> pd.DataFrame:
        """Mean of each feature over the 20 recordings (or 200 segments) of every test session."""
        rows = []
        for level in LEVELS:
            d = self.store.table(level)
            for (h, t), g in d.groupby(["health", "test"]):
                rows.append(dict(level=level, health=h, test=t, A1=g.A1.mean(), A2=g.A2.mean(), rms2=g.rms2.mean()))
        return pd.DataFrame(rows)

    def band_edges(self) -> pd.DataFrame:
        bin_hz = self.cfg.fs / self.cfg.nfft
        rows = []
        for level in LEVELS:
            d = self.store.table(level)
            for h in HEALTH_STATES:
                e = d[d.health == h]
                for k, ft in zip(("f1", "f2"), self.cfg.targets_hz):
                    on = ((e[k] - (ft - self.cfg.half_band_hz)).abs() <= bin_hz) | \
                         ((e[k] - (ft + self.cfg.half_band_hz)).abs() <= bin_hz)
                    rows.append(dict(level=level, health=h, harmonic=k, n_on_edge=int(on.sum()), n_peaks=len(e)))
        return pd.DataFrame(rows)

    def screening_removed(self) -> pd.DataFrame:
        rows = []
        for h, t, c in self.store.cells():
            P, _ = self.store.points(h, t, c, "segmented")
            rows.append(dict(health=h, test=t, case=c, n_points=len(P),
                             n_removed=int(len(P) - Geometry.screen_mask(P, self.cfg.outlier_pct).sum())))
        return pd.DataFrame(rows)

    # ----- checks of the design assumptions and of single test sessions -----------
    def _array(self, health: str, feature: str, level: str) -> np.ndarray:
        d = self.store.table(level)
        d = d[d.health == health].sort_values(["test", "case", "recording"] + (["segment"] if level == "segmented" else []))
        shape = (len(TESTS), len(CASES), self.cfg.n_recordings) + ((self.cfg.n_segments,) if level == "segmented" else ())
        return d[feature].to_numpy().reshape(shape)

    @staticmethod
    def _nested(y: np.ndarray) -> Dict[str, float]:
        """Nested ANOVA (session > assembly state > recording [> segment]); same estimators as Table 3."""
        a, b, n = y.shape[:3]
        if y.ndim == 4:
            m = y.shape[3]
            yr = y.mean(3)
            MS_S = np.sum((y - yr[..., None]) ** 2) / (a * b * n * (m - 1))
        else:
            m, yr, MS_S = 1, y, None
        ya = yr.mean(2); yt = ya.mean(1); g = yt.mean()
        MS_R = m * np.sum((yr - ya[..., None]) ** 2) / (a * b * (n - 1))
        MS_A = n * m * np.sum((ya - yt[:, None]) ** 2) / (a * (b - 1))
        MS_T = b * n * m * np.sum((yt - g) ** 2) / (a - 1)
        vS = MS_S if MS_S is not None else 0.0
        vR = MS_R if MS_S is None else max((MS_R - MS_S) / m, 0.0)
        vA = max((MS_A - MS_R) / (n * m), 0.0)
        vT = max((MS_T - MS_A) / (b * n * m), 0.0)
        vW = vR + vS
        tot = vW + vA + vT
        return dict(ratio_sI_sr=math.sqrt(tot / vW), ICC_A=vA / tot, ICC_T=vT / tot,
                    p_A=float(stats.f.sf(MS_A / MS_R, a * (b - 1), a * b * (n - 1))),
                    p_T=float(stats.f.sf(MS_T / MS_A, a - 1, a * (b - 1))))

    def log_scale_components(self) -> pd.DataFrame:
        """Variance components and global F-tests of the features and of their logarithms."""
        rows = []
        for level in LEVELS:
            for h in HEALTH_STATES:
                for f in ("A1", "A2"):
                    y = self._array(h, f, level)
                    r, rl = self._nested(y), self._nested(np.log(y))
                    rows.append(dict(level=level, health=h, feature=f,
                                     **{k: v for k, v in r.items()}, **{f"{k}_log": v for k, v in rl.items()}))
        return pd.DataFrame(rows)

    def equal_spread(self) -> pd.DataFrame:
        """Brown-Forsythe test of equal spread over the 16 assembly states (recording level;
        segment values averaged per recording), on the features and on their logarithms."""
        rows = []
        for level in LEVELS:
            d = self.store.table(level)
            if level == "segmented":
                d = d.groupby(["health", "test", "case", "recording"], as_index=False)[["A1", "A2"]].mean()
            for h in HEALTH_STATES:
                for f in ("A1", "A2"):
                    groups = [g[f].to_numpy() for _, g in d[d.health == h].groupby(["test", "case"])]
                    sd = np.array([np.std(x, ddof=1) for x in groups])
                    rows.append(dict(level=level, health=h, feature=f, sd_max_over_min=float(sd.max() / sd.min()),
                                     p_brown_forsythe=float(stats.levene(*groups, center="median").pvalue),
                                     p_brown_forsythe_log=float(stats.levene(*[np.log(x) for x in groups],
                                                                             center="median").pvalue)))
        return pd.DataFrame(rows)

    def crossed_components(self) -> pd.DataFrame:
        """ICC_T and s_I/s_r of the full signals with the cases nested in the sessions (Table 3)
        and with the cases as a fixed factor crossed with the sessions (restricted mixed model)."""
        rows = []
        for h in HEALTH_STATES:
            for f in ("A1", "A2"):
                y = self._array(h, f, "full")
                a, b, n = y.shape
                m_ij = y.mean(2); m_i = m_ij.mean(1); m_j = m_ij.mean(0); g = y.mean()
                MS_T = b * n * np.sum((m_i - g) ** 2) / (a - 1)
                MS_TC = n * np.sum((m_ij - m_i[:, None] - m_j[None, :] + g) ** 2) / ((a - 1) * (b - 1))
                MS_W = np.sum((y - m_ij[:, :, None]) ** 2) / (a * b * (n - 1))
                vTC = max((MS_TC - MS_W) / n, 0.0); vT = max((MS_T - MS_TC) / (b * n), 0.0)
                tot = MS_W + vTC + vT
                nest = self._nested(y)
                rows.append(dict(health=h, feature=f, ICC_T_nested=nest["ICC_T"], ICC_T_crossed=vT / tot,
                                 ratio_nested=nest["ratio_sI_sr"], ratio_crossed=math.sqrt(tot / MS_W),
                                 p_T_nested=nest["p_T"], p_T_crossed=float(stats.f.sf(MS_T / MS_TC, a - 1, (a - 1) * (b - 1)))))
        return pd.DataFrame(rows)

    def task_check_variants(self) -> pd.DataFrame:
        """Conservative task-check ratios (point estimates) for the feature pair, each feature alone,
        the features standardised by the pooled within-state standard deviation, and the distances
        projected on the direction from the healthy to the damaged mean centroid."""
        rows = []
        for level in LEVELS:
            d = self.store.table(level)
            dr = d if level == "full" else d.groupby(["health", "test", "case", "recording"], as_index=False)[["A1", "A2"]].mean()
            sw = np.sqrt(dr.groupby(["health", "test", "case"])[["A1", "A2"]].var(ddof=1).mean()).to_numpy()
            C = {h: np.array([self.store.points(h, t, c, level)[0].mean(axis=0) for t in TESTS for c in CASES])
                 for h in HEALTH_STATES}
            u = C["damaged"].mean(0) - C["healthy"].mean(0)
            u = u / np.linalg.norm(u)
            variants = (("both features", lambda X: X), ("A1 only", lambda X: X[:, :1]), ("A2 only", lambda X: X[:, 1:]),
                        ("standardised", lambda X: X / sw), ("along class direction", lambda X: (X @ u)[:, None]))
            for name, tf in variants:
                Ch, Cd = tf(C["healthy"]), tf(C["damaged"])
                Delta = min(np.linalg.norm(a - b) for a in Ch for b in Cd)
                dh = max(np.linalg.norm(a - b) for a, b in itertools.combinations(Ch, 2))
                dd = max(np.linalg.norm(a - b) for a, b in itertools.combinations(Cd, 2))
                rows.append(dict(level=level, variant=name, Delta_over_delta_healthy=Delta / dh,
                                 Delta_over_delta_damaged=Delta / dd))
        return pd.DataFrame(rows)

    def harmonic_check(self) -> pd.DataFrame:
        """Is A2 the second harmonic of the fault line?  |f2 - 2 f1| of every observation, and the
        level of A1 and A2 of the damaged bearing relative to the healthy bearing (session means)."""
        rows = []
        for level in LEVELS:
            d = self.store.table(level)
            for h in HEALTH_STATES:
                e = d[d.health == h]
                dev = (e.f2 - 2 * e.f1).abs()
                rows.append(dict(level=level, health=h, quantity="|f2 - 2 f1| [Hz]", median=float(dev.median()),
                                 q90=float(dev.quantile(0.9)), share=float(np.mean(dev < 0.5)), note="share within 0.5 Hz"))
            m = d.groupby(["health", "test"])[["A1", "A2"]].mean()
            for f in ("A1", "A2"):
                r = m.loc["damaged", f] / m.loc["healthy", f]
                hmax = d[d.health == "healthy"][f].max()
                rows.append(dict(level=level, health="damaged/healthy", quantity=f"{f} session-mean ratio",
                                 median=float(r.median()), q90=np.nan, share=float(np.mean(d[d.health == "damaged"][f] > hmax)),
                                 note=f"min {r.min():.2f}, max {r.max():.2f}; share = damaged values above the largest healthy value"))
        return pd.DataFrame(rows)

    def speed_check(self) -> pd.DataFrame:
        """Stability of the 1xBPFO peak frequency of the damaged bearing (a proxy for the shaft speed)."""
        rows = []
        for level in LEVELS:
            e = self.store.table(level)
            e = e[e.health == "damaged"]
            for t, g in list(e.groupby("test")) + [("all", e)]:
                rows.append(dict(level=level, test=t, f1_mean=float(g.f1.mean()), f1_sd=float(g.f1.std(ddof=1)),
                                 f1_min=float(g.f1.min()), f1_max=float(g.f1.max()),
                                 offset_from_theory_hz=float(g.f1.mean() - self.cfg.targets_hz[0]),
                                 sd_percent=float(100 * g.f1.std(ddof=1) / g.f1.mean())))
        return pd.DataFrame(rows)

    def harmonic_ratio_by_session(self) -> pd.DataFrame:
        """Median A2/A1 and mean A1, A2 of the damaged bearing per session (sessions in time order)."""
        rows = []
        for level in LEVELS:
            e = self.store.table(level)
            e = e[e.health == "damaged"]
            for t, g in e.groupby("test"):
                rows.append(dict(level=level, test=t, median_A2_over_A1=float((g.A2 / g.A1).median()),
                                 mean_A1=float(g.A1.mean()), mean_A2=float(g.A2.mean())))
        return pd.DataFrame(rows)

    @staticmethod
    def _bh(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float); n = len(p); o = np.argsort(p)
        q = p[o] * n / np.arange(1, n + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        out = np.empty(n); out[o] = np.minimum(q, 1.0)
        return out

    def multiplicity_families(self, inference: pd.DataFrame) -> pd.DataFrame:
        """Benjamini-Hochberg (BH) and Benjamini-Yekutieli (BY) adjustment of the permutation
        p-values for three choices of the family, with the number of p-values at the floor 2/252
        that BH needs before it can reject anything in a family of that size."""
        t = inference[inference.case != "C1"].copy()
        floor = 2.0 / 252.0
        rows = []
        for name, keys in (("all 48", None), ("per signal length", ["level"]), ("per signal length and health state", ["level", "health"])):
            groups = [t] if keys is None else [g for _, g in t.groupby(keys)]
            n_bh = n_by = 0
            for g in groups:
                q = self._bh(g.perm_p.to_numpy())
                c = np.sum(1.0 / np.arange(1, len(g) + 1))
                n_bh += int(np.sum(q < self.cfg.alpha)); n_by += int(np.sum(np.minimum(q * c, 1) < self.cfg.alpha))
            m = len(groups[0])
            rows.append(dict(family=name, family_size=m, n_families=len(groups), raw=int(np.sum(t.perm_p < self.cfg.alpha)),
                             BH=n_bh, BY=n_by, floor_values_needed=int(math.ceil(floor * m / self.cfg.alpha)),
                             BH_by_level=str({lv: int(np.sum(self._bh(g.perm_p.to_numpy()) < self.cfg.alpha))
                                              for lv, g in t.groupby("level")}) if keys == ["level"] else ""))
        return pd.DataFrame(rows)

    def shift_size_by_case(self) -> pd.DataFrame:
        """Friedman test of whether the size of the centroid shift S depends on the intervention case
        (sessions as blocks), and the case with the largest S in each session."""
        rows = []
        for level in LEVELS:
            for h in HEALTH_STATES:
                S = np.array([[Geometry.shift(self.store.points(h, t, c, level)[0], self.store.points(h, t, "C1", level)[0])
                               for c in CASES[1:]] for t in TESTS])
                rows.append(dict(level=level, health=h, p_friedman=float(stats.friedmanchisquare(*S.T).pvalue),
                                 largest=",".join(CASES[1:][int(np.argmax(r))] for r in S)))
        return pd.DataFrame(rows)

    def run(self, folder: Path, inference: pd.DataFrame, n_rep_power: int = 1000,
            verbose: bool = True) -> Dict[str, pd.DataFrame]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = {}
        out["loso_variance_components"], out["loso_task_check"] = self.leave_one_session_out()
        out["task_check_pairs"] = self.task_check_pairs()
        out["crossed_case_effect"] = self.crossed_case_effect()
        out["recording_order_drift"] = self.recording_order_drift()
        out["signal_power"] = self.signal_power()
        out["observation_separation"] = self.observation_separation()
        out["detections_by_case"] = self.detections_by_case(inference)
        out["damaged_spread"] = self.damaged_spread()
        out["new_session_vs_c4"] = self.new_session_vs_c4()
        out["session_means"] = self.session_means()
        out["band_edges"] = self.band_edges()
        out["screening_removed"] = self.screening_removed()
        out["power_vs_recordings"] = SyntheticCheck(self.cfg).run_power(n_rep=n_rep_power)
        out["log_scale_components"] = self.log_scale_components()
        out["equal_spread"] = self.equal_spread()
        out["crossed_components"] = self.crossed_components()
        out["task_check_variants"] = self.task_check_variants()
        out["harmonic_check"] = self.harmonic_check()
        out["speed_check"] = self.speed_check()
        out["harmonic_ratio_by_session"] = self.harmonic_ratio_by_session()
        out["multiplicity_families"] = self.multiplicity_families(inference)
        out["shift_size_by_case"] = self.shift_size_by_case()
        out["synthetic_elongated"] = SyntheticCheck(self.cfg).run_elongated()
        for k, v in out.items():
            v.to_csv(folder / f"{k}.csv", index=False)
        if verbose:
            print(f"{len(out)} tables written to {folder}")
        return out


# ---------------------------------------------------------------------------
# Running the main tables for one feature variant, and comparing the variants
# ---------------------------------------------------------------------------

class AnalysisRunner:
    """Computes and saves the main result tables for one feature store (one variant)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def run(self, store: FeatureStore, folder: Path, n_boot: Optional[int] = None,
            n_perm_global: Optional[int] = None, verbose: bool = True) -> Dict[str, pd.DataFrame]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        out = {}
        out["metrics"] = MetricTable(self.cfg, store).build()
        out["inference"] = Inference(self.cfg, store).run()
        out["variance_components"] = VarianceComponents(self.cfg, store).run()
        out["global_test"] = GlobalTest(self.cfg, store).run(n_perm=n_perm_global)
        out["task_check"] = TaskCheck(self.cfg, store).run(n_boot=n_boot)
        out["small_sample"], out["small_sample_summary"] = SmallSampleCheck(self.cfg, store).run(
            out["metrics"], out["inference"])
        for k, v in out.items():
            v.to_csv(folder / f"{k}.csv", index=False)
        if verbose:
            print(f"{store.variant}: {len(out)} tables written to {folder} ({time.time() - t0:.0f} s)")
        return out


class VariantComparison:
    """Unnormalised against normalised features. S, D_hull and D_Sigma have different units in
    the two variants, so only the dimensionless quantities are compared: rho_Sigma, S_M, the
    permutation p-values, the variance-component ratios and the task-check ratios."""

    KEYS = ["health", "test", "case", "level"]

    @classmethod
    def comparisons(cls, tabs_u: Dict[str, pd.DataFrame], tabs_n: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        def one(t):
            m = t["metrics"][t["metrics"].case != "C1"][cls.KEYS + ["rho_sigma", "S_M"]]
            i = t["inference"][t["inference"].case != "C1"][cls.KEYS + ["perm_p", "perm_p_M"]]
            return m.merge(i, on=cls.KEYS)
        c = one(tabs_u).merge(one(tabs_n), on=cls.KEYS, suffixes=("_unnormalised", "_normalised"))
        c["rho_ratio_normalised_over_unnormalised"] = c.rho_sigma_normalised / c.rho_sigma_unnormalised
        return c

    @staticmethod
    def detection_summary(comp: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        rows = []
        for (h, lv), d in comp.groupby(["health", "level"]):
            u, n = d.perm_p_unnormalised < alpha, d.perm_p_normalised < alpha
            rows.append(dict(health=h, level=lv, comparisons=len(d), detected_unnormalised=int(u.sum()),
                             detected_normalised=int(n.sum()), detected_both=int((u & n).sum()),
                             median_rho_ratio=float(d.rho_ratio_normalised_over_unnormalised.median())))
        d = pd.DataFrame(rows)
        tot = dict(health="all", level="all", comparisons=int(d.comparisons.sum()),
                   detected_unnormalised=int(d.detected_unnormalised.sum()),
                   detected_normalised=int(d.detected_normalised.sum()), detected_both=int(d.detected_both.sum()),
                   median_rho_ratio=float(comp.rho_ratio_normalised_over_unnormalised.median()))
        return pd.concat([d, pd.DataFrame([tot])], ignore_index=True)

    @staticmethod
    def side_by_side(tab_u: pd.DataFrame, tab_n: pd.DataFrame, keys: Sequence[str], cols: Sequence[str]) -> pd.DataFrame:
        a = tab_u[list(keys) + list(cols)]
        b = tab_n[list(keys) + list(cols)]
        return a.merge(b, on=list(keys), suffixes=("_unnormalised", "_normalised"))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def set_plot_style() -> None:
    import matplotlib
    matplotlib.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": "cmr10",
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


class Plotter:
    """All figures. Every figure is saved as an individual PNG (and PDF) so that
    panels can be assembled as subfigures in LaTeX; captions are written in LaTeX."""

    REC_COLOURS = ["blue", "black", "green", "red", "purple"]
    REC_MARKERS = ["o", "s", "^", "*", "P"]
    CASE_COLOURS = ["blue", "black", "green", "red"]
    CASE_MARKERS = ["o", "s", "^", "*"]

    def __init__(self, cfg: Config):
        self.cfg = cfg
        set_plot_style()

    # ----- helpers -----------------------------------------------------------
    @staticmethod
    def _save(fig, path: Optional[Path], pdf: bool = True) -> None:
        import matplotlib.pyplot as plt
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path.with_suffix(".png"))
            if pdf:
                fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)

    @staticmethod
    def _sci(ax, axis: str = "both", power: int = -3) -> None:
        import matplotlib.ticker as mt
        f = mt.ScalarFormatter(useMathText=True)
        f.set_powerlimits((power, power))
        if axis in ("x", "both"):
            ax.xaxis.set_major_formatter(f)
        if axis in ("y", "both"):
            f2 = mt.ScalarFormatter(useMathText=True)
            f2.set_powerlimits((power, power))
            ax.yaxis.set_major_formatter(f2)

    # ----- peak verification ---------------------------------------------------
    def peak_verification(self, freq: np.ndarray, spec: np.ndarray, peaks: Dict,
                          save_path: Optional[Path] = None, fmax: float = 1000.0,
                          zoom_half_width_hz: float = 15.0):
        """SES 0-fmax Hz with the selected peaks as red dots (top), and zoomed views
        around each harmonic with the +/- half-band search window shaded (bottom)."""
        import matplotlib.pyplot as plt
        amps = [peaks["A1"], peaks["A2"]]
        fpk = [peaks["f1"], peaks["f2"]]
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.35, wspace=0.25)
        ax = fig.add_subplot(gs[0, :])
        m = freq <= fmax
        ax.plot(freq[m], spec[m], color="black", lw=0.6)
        ymax = max(spec[m & (freq >= 2.0)].max(), max(amps)) * 1.15
        for h, (a, f) in enumerate(zip(amps, fpk), start=1):
            ax.scatter(f, a, color="red", s=60, zorder=3)
            ax.text(f + 8, a + 0.04 * ymax, f"{h} x BPFO", color="red", fontsize=14, ha="left", va="bottom",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
        ax.set_xlim(0, fmax)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel(r"Amplitude")
        self._sci(ax, "y")
        for h, (a, f, ft) in enumerate(zip(amps, fpk, self.cfg.targets_hz)):
            axz = fig.add_subplot(gs[1, h])
            mz = (freq >= ft - zoom_half_width_hz) & (freq <= ft + zoom_half_width_hz)
            axz.axvspan(ft - self.cfg.half_band_hz, ft + self.cfg.half_band_hz, color="0.85", zorder=0)
            axz.plot(freq[mz], spec[mz], color="black", lw=0.8)
            axz.scatter(f, a, color="red", s=60, zorder=3)
            axz.set_xlim(ft - zoom_half_width_hz, ft + zoom_half_width_hz)
            axz.set_ylim(0, max(spec[mz].max(), a) * 1.15)
            axz.set_xlabel("Frequency [Hz]")
            axz.set_ylabel(r"Amplitude")
            axz.text(0.02, 0.95, f"{h + 1} x BPFO", transform=axz.transAxes, color="red", fontsize=14, va="top")
            self._sci(axz, "y")
        self._save(fig, save_path, pdf=False)
        return fig

    # ----- feature-space plots -------------------------------------------------
    @staticmethod
    def _hull_patch(ax, P: np.ndarray, colour: str, pct: float):
        Q = P[Geometry.screen_mask(P, pct)]
        H = Geometry.hull(Q)
        if H is None:
            return np.nan
        v = np.append(H.vertices, H.vertices[0])
        ax.plot(Q[v, 0], Q[v, 1], color=colour, ls="--", lw=1.5, alpha=0.8)
        ax.fill(Q[v, 0], Q[v, 1], color=colour, alpha=0.10)
        return float(np.sqrt(H.volume))

    @staticmethod
    def _fmt_e(v: float) -> str:
        """Dispersion for the legends, in units of 10^-4 as in the tables and heatmaps."""
        if not np.isfinite(v):
            return "n/a"
        return rf"{v * 1e4:.1f}\times 10^{{-4}}"

    def within_case(self, store: FeatureStore, health: str, test: str, out_dir: Path,
                    pct: Optional[float] = None) -> Dict[str, Path]:
        """One panel per case: 1 s segments of each recording with its convex hull and
        centroid (mean of the recording's segments). Axis limits are shared by the four panels."""
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        pct = self.cfg.outlier_pct if pct is None else pct
        allP = np.vstack([store.points(health, test, c, "segmented")[0] for c in CASES])
        pad = 0.05 * (allP.max(axis=0) - allP.min(axis=0))
        lo, hi = np.maximum(allP.min(axis=0) - pad, 0), allP.max(axis=0) + pad
        paths = {}
        for c in CASES:
            P, g = store.points(health, test, c, "segmented")
            fig, ax = plt.subplots(figsize=(7, 6))
            handles = []
            for i, r in enumerate(np.unique(g)):
                Q = P[g == r]
                ax.scatter(Q[:, 0], Q[:, 1], color=self.REC_COLOURS[i], marker=self.REC_MARKERS[i], s=40, alpha=0.45)
                D = self._hull_patch(ax, Q, self.REC_COLOURS[i], pct)
                mu = Q.mean(axis=0)
                ax.scatter(*mu, marker="D", s=90, color=self.REC_COLOURS[i], edgecolor="black", lw=1.2, zorder=4)
                handles.append(Line2D([], [], color=self.REC_COLOURS[i], marker=self.REC_MARKERS[i], ls="None",
                                      markersize=9, label=rf"{c}-R{r}: $\sqrt{{\mathrm{{Area}}}}={self._fmt_e(D)}$"))
            handles.append(Line2D([], [], color="black", marker="D", ls="None", markerfacecolor="white",
                                  markersize=9, label="Centroid"))
            ax.legend(handles=handles, loc="best", fontsize=11)
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.set_xlabel(r"1$\times$BPFO amplitude"); ax.set_ylabel(r"2$\times$BPFO amplitude")
            ax.grid(True, ls="--", alpha=0.4)
            self._sci(ax)
            p = Path(out_dir) / f"fig_within_case_{health}_{test}_{c}"
            self._save(fig, p)
            paths[c] = p
        return paths

    def across_case(self, store: FeatureStore, health: str, test: str, out_dir: Path) -> Dict[str, Path]:
        """Cases C1-C4 of one test with case hulls and centroids; one figure per level."""
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        paths = {}
        for level in LEVELS:
            pct = self.cfg.outlier_pct if level == "segmented" else 100.0
            fig, ax = plt.subplots(figsize=(7, 6))
            handles = []
            for i, c in enumerate(CASES):
                P, _ = store.points(health, test, c, level)
                ax.scatter(P[:, 0], P[:, 1], color=self.CASE_COLOURS[i], marker=self.CASE_MARKERS[i],
                           s=40 if level == "segmented" else 90, alpha=0.45 if level == "segmented" else 0.8)
                D = self._hull_patch(ax, P, self.CASE_COLOURS[i], pct)
                ax.scatter(*P.mean(axis=0), marker="D", s=110, color=self.CASE_COLOURS[i], edgecolor="black",
                           lw=1.2, zorder=4)
                handles.append(Line2D([], [], color=self.CASE_COLOURS[i], marker=self.CASE_MARKERS[i], ls="None",
                                      markersize=9, label=rf"{c}: $\sqrt{{\mathrm{{Area}}}}={self._fmt_e(D)}$"))
            handles.append(Line2D([], [], color="black", marker="D", ls="None", markerfacecolor="white",
                                  markersize=9, label="Centroid"))
            ax.legend(handles=handles, loc="best", fontsize=11)
            ax.set_xlabel(r"1$\times$BPFO amplitude"); ax.set_ylabel(r"2$\times$BPFO amplitude")
            ax.grid(True, ls="--", alpha=0.4)
            self._sci(ax)
            p = Path(out_dir) / f"fig_across_case_{health}_{test}_{level}"
            self._save(fig, p)
            paths[level] = p
        return paths

    def cluster_map(self, store: FeatureStore, level: str, save_path: Path):
        """Centroid of every assembly state of both health states (the centroids used in the task check)."""
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        fig, ax = plt.subplots(figsize=(7, 6))
        session_markers = dict(zip(TESTS, ("o", "s", "^", "D")))
        for h, col in (("healthy", "tab:blue"), ("damaged", "tab:red")):
            for t in TESTS:
                C = np.array([store.points(h, t, c, level)[0].mean(axis=0) for c in CASES])
                ax.scatter(C[:, 0], C[:, 1], color=col, marker=session_markers[t], s=60, edgecolor="black", lw=0.6)
        handles = [Line2D([], [], color=col, marker="o", ls="None", markersize=8, markeredgecolor="black",
                          label=f"{h.capitalize()} bearing") for h, col in (("healthy", "tab:blue"), ("damaged", "tab:red"))]
        handles += [Line2D([], [], color="0.6", marker=session_markers[t], ls="None", markersize=8,
                           markeredgecolor="black", label=f"Session {t}") for t in TESTS]
        ax.set_xlabel(r"1$\times$BPFO amplitude"); ax.set_ylabel(r"2$\times$BPFO amplitude")
        ax.legend(handles=handles, fontsize=11)
        ax.grid(True, ls="--", alpha=0.4)
        self._sci(ax)
        self._save(fig, save_path)

    # ----- heatmaps (one PNG per panel) ----------------------------------------
    def heatmap_panel(self, data: np.ndarray, col_labels: Sequence[str], unit_text: str,
                      cmap_name: str, log_scale: bool, save_path: Path,
                      vmin: Optional[float] = None, vmax: Optional[float] = None, fmt: str = "{:.2f}"):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.0, 4.2))
        cmap = plt.get_cmap(cmap_name)
        if log_scale:
            plot_data = np.log10(data)
            lmin, lmax = float(np.nanmin(plot_data)), float(np.nanmax(plot_data))
            norm = plt.Normalize(vmin=lmin, vmax=lmax)
        else:
            plot_data = data
            norm = plt.Normalize(vmin=np.nanmin(data) if vmin is None else vmin,
                                 vmax=np.nanmax(data) if vmax is None else vmax)
        im = ax.imshow(plot_data, cmap=cmap, norm=norm, aspect="auto")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                if not np.isfinite(v):
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=12)
                    continue
                rgba = cmap(norm(plot_data[i, j]))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(j, i, fmt.format(v), ha="center", va="center",
                        color="white" if lum < 0.55 else "black", fontsize=13)
        ax.set_xticks(range(data.shape[1])); ax.set_xticklabels(col_labels)
        ax.set_yticks(range(data.shape[0])); ax.set_yticklabels(TESTS)
        ax.set_xlabel("Intervention case"); ax.set_ylabel("Test session")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=11)
        if log_scale:
            ticks = np.linspace(lmin, lmax, 5)
            cbar.set_ticks(ticks)
            cbar.set_ticklabels([f"{10 ** t:.2f}" for t in ticks])
        cbar.set_label(unit_text, fontsize=16)
        fig.tight_layout()
        self._save(fig, save_path, pdf=False)

    def heatmaps(self, metrics: pd.DataFrame, out_dir: Path, power: int = -4, tag: str = "") -> List[Path]:
        """D_hull, D_Sigma, S and rho_Sigma; D_hull, D_Sigma and S share a colour scale within
        each health state, rho_Sigma uses an independent log scale per panel.

        D_hull, D_Sigma and S are shown in units of 10^power (power = -4 for the unnormalised
        amplitudes); tag is appended to the file names (e.g. "_normalised")."""
        sc = 10.0 ** (-power)
        specs = [
            ("D_hull", CASES, rf"$D_{{\mathrm{{hull}}}}~(\times 10^{{{power}}})$", "viridis", False, sc),
            ("D_sigma", CASES, rf"$D_\Sigma~(\times 10^{{{power}}})$", "viridis", False, sc),
            ("S", CASES[1:], rf"$S~(\times 10^{{{power}}})$", "plasma", False, sc),
            ("rho_sigma", CASES[1:], r"$\rho_\Sigma$", "RdBu_r", True, 1.0),
        ]
        out = []
        for metric, cols, unit, cmap, logs, scale in specs:
            for h in HEALTH_STATES:
                mats = {}
                for lv in LEVELS:
                    sub = metrics[(metrics.health == h) & (metrics.level == lv)]
                    mats[lv] = (sub.pivot(index="test", columns="case", values=metric)
                                .reindex(index=list(TESTS), columns=list(cols)).to_numpy() * scale)
                both = np.concatenate([m.ravel() for m in mats.values()])
                vmin, vmax = (None, None) if logs else (np.nanmin(both), np.nanmax(both))
                for lv, mat in mats.items():
                    p = Path(out_dir) / f"fig_heatmap_{metric}_{h}_{lv}{tag}.png"
                    self.heatmap_panel(mat, cols, unit, cmap, logs, p, vmin=vmin, vmax=vmax)
                    out.append(p)
        return out

    # ----- robustness figures ---------------------------------------------------
    def interval_plot(self, metrics: pd.DataFrame, intervals: pd.DataFrame, metric: str,
                      health: str, level: str, save_path: Path, ref_line: Optional[float] = None,
                      ylabel: str = ""):
        """Point estimates with 95 % bootstrap intervals (or +/- 2 jackknife SE for D_hull)."""
        import matplotlib.pyplot as plt
        m = metrics[(metrics.health == health) & (metrics.level == level)]
        iv = intervals[(intervals.health == health) & (intervals.level == level)]
        df = m.merge(iv, on=["health", "test", "case", "level"], suffixes=("", "_iv"))
        if metric != "D_hull" and metric != "D_sigma":
            df = df[df.case != "C1"]
        df = df.sort_values(["test", "case"]).reset_index(drop=True)
        x = np.arange(len(df))
        y = df[metric].to_numpy()
        if metric == "D_hull":
            lo, hi = np.maximum(y - 2 * df["D_hull_jk_se"].to_numpy(), 0.0), y + 2 * df["D_hull_jk_se"].to_numpy()
        else:
            lo, hi = df[f"{metric}_lo"].to_numpy(), df[f"{metric}_hi"].to_numpy()
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="o", capsize=4,
                    color="black", ecolor="0.4")
        if ref_line is not None:
            ax.axhline(ref_line, color="red", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t}-{c}" for t, c in zip(df.test, df.case)], rotation=60, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=18)
        ax.grid(True, ls="--", alpha=0.4)
        fig.tight_layout()
        self._save(fig, save_path)

    def rho_interval_grid(self, metrics: pd.DataFrame, intervals: pd.DataFrame, save_path: Path,
                          alpha: float = 0.05):
        """rho_Sigma of every intervention with its 95 % recording-level bootstrap interval,
        for the four combinations of health state and signal length in one 2 x 2 grid.
        Filled markers: permutation p-value below alpha; open markers: the others."""
        import matplotlib.pyplot as plt
        df = metrics.merge(intervals, on=["health", "test", "case", "level"], suffixes=("", "_iv"))
        df = df[df.case != "C1"]
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
        titles = {("healthy", "segmented"): "(a) Healthy bearing, segmented signal",
                  ("healthy", "full"): "(b) Healthy bearing, full signal",
                  ("damaged", "segmented"): "(c) Damaged bearing, segmented signal",
                  ("damaged", "full"): "(d) Damaged bearing, full signal"}
        for ax, ((h, lv), title) in zip(axes.ravel(), titles.items()):
            d = df[(df.health == h) & (df.level == lv)].sort_values(["test", "case"]).reset_index(drop=True)
            x = np.arange(len(d))
            y = d.rho_sigma.to_numpy()
            lo, hi = d.rho_sigma_lo.to_numpy(), d.rho_sigma_hi.to_numpy()
            sig = (d.perm_p < alpha).to_numpy()
            ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="none",
                        ecolor="0.45", capsize=3, lw=1)
            ax.scatter(x[sig], y[sig], color="black", s=36, zorder=3, label=rf"$p<{alpha}$")
            ax.scatter(x[~sig], y[~sig], facecolor="white", edgecolor="black", s=36, zorder=3,
                       label=rf"$p\geq{alpha}$")
            ax.axhline(1.0, color="red", ls="--", lw=1)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{t}-{c}" for t, c in zip(d.test, d.case)], rotation=60, fontsize=10)
            ax.set_ylabel(r"$\rho_\Sigma$", fontsize=14)
            ax.set_title(title, fontsize=12)
            ax.tick_params(axis="y", labelsize=11)
            ax.grid(True, ls="--", alpha=0.4)
        axes[0, 0].legend(fontsize=10, loc="upper right")
        fig.tight_layout()
        self._save(fig, save_path)

    def screening_sweep(self, sweep: pd.DataFrame, health: str, save_path: Path):
        """Change of the segmented D_hull of every assembly state relative to its value at
        the reference threshold (cfg.outlier_pct), for each screening threshold."""
        import matplotlib.pyplot as plt
        ref_pct = self.cfg.outlier_pct
        sub = sweep[sweep.health == health]
        ref = sub[sub.pct == ref_pct].set_index(["test", "case"]).D_hull
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for (t, c), g in sub.groupby(["test", "case"]):
            g = g.sort_values("pct")
            change = (g.D_hull.to_numpy() / ref.loc[(t, c)] - 1.0) * 100.0
            ax.plot(g.pct, change, marker="o", lw=1, alpha=0.7)
        ax.axvline(ref_pct, color="red", ls="--", lw=1)
        ax.axhline(0.0, color="0.5", ls=":", lw=1)
        ax.set_xlabel("Screening threshold [%]  (100 = no screening)")
        ax.set_ylabel(r"Change in $D_{\mathrm{hull}}$ [%]")
        ax.grid(True, ls="--", alpha=0.4)
        fig.tight_layout()
        self._save(fig, save_path)

    def dispersion_comparison(self, metrics: pd.DataFrame, save_path: Path):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        for (h, lv), g in metrics.groupby(["health", "level"]):
            ax.scatter(g.D_hull, g.D_sigma, label=f"{h}, {lv}", s=40,
                       marker="o" if lv == "segmented" else "s", alpha=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$D_{\mathrm{hull}}=\sqrt{\mathrm{Area}(H)}$")
        ax.set_ylabel(r"$D_\Sigma=(\det\hat\Sigma)^{1/4}$")
        ax.legend(fontsize=11)
        ax.grid(True, which="both", ls="--", alpha=0.3)
        fig.tight_layout()
        self._save(fig, save_path)

    def subsample_hist(self, draws: np.ndarray, D_full: float, D_seg: float, save_path: Path):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(draws[np.isfinite(draws)], bins=40, color="0.7", edgecolor="black")
        ax.axvline(D_full, color="red", lw=2, label="Full signal (5 recordings)")
        ax.axvline(D_seg, color="blue", lw=2, ls="--", label="All segments")
        finite = draws[np.isfinite(draws)]
        ax.set_xlim(0.0, 1.08 * max(finite.max(), D_full, D_seg))
        ax.set_xlabel(r"$D_{\mathrm{hull}}$ of 5 segments drawn at random")
        ax.set_ylabel("Count")
        ax.legend(fontsize=11)
        self._sci(ax, "x")
        fig.tight_layout()
        self._save(fig, save_path)

    def variant_comparison(self, comp: pd.DataFrame, save_path: Path, alpha: float = 0.05):
        """rho_Sigma of the normalised features against rho_Sigma of the unnormalised features,
        one point per intervention comparison. Filled: p < alpha in both variants; half: in one;
        open: in neither. Points below the diagonal lose part of their shift after normalisation."""
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
        for ax, h in zip(axes, HEALTH_STATES):
            d = comp[comp.health == h]
            for lv, mk in (("segmented", "o"), ("full", "s")):
                e = d[d.level == lv]
                su, sn = e.perm_p_unnormalised < alpha, e.perm_p_normalised < alpha
                groups = ((su & sn, dict(color="black"), "detected in both"),
                          (su ^ sn, dict(color="0.6", edgecolor="black"), "unnormalised only"),
                          (~(su | sn), dict(facecolor="white", edgecolor="black"), "detected in neither"))
                for sel, style, text in groups:
                    if sel.any():   # an empty group would leave an empty legend entry
                        ax.scatter(e.rho_sigma_unnormalised[sel], e.rho_sigma_normalised[sel], marker=mk,
                                   s=45, label=f"{lv}, {text}", **style)
            v = np.concatenate([d.rho_sigma_unnormalised, d.rho_sigma_normalised])
            lo, hi = np.nanmin(v) * 0.7, np.nanmax(v) * 1.4
            ax.plot([lo, hi], [lo, hi], color="red", ls="--", lw=1)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            import matplotlib.ticker as mt
            ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo <= t <= hi]
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(mt.FixedLocator(ticks))
                axis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
                axis.set_minor_formatter(mt.NullFormatter())
            ax.set_xlabel(r"$\rho_\Sigma$, unnormalised features")
            ax.set_ylabel(r"$\rho_\Sigma$, normalised features")
            ax.set_title(f"{h.capitalize()} bearing", fontsize=14)
            ax.grid(True, which="both", ls="--", alpha=0.3)
        # one legend with every marker type that appears in either panel
        handles = {}
        for ax in axes:
            for hd, lb in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lb, hd)
        order = [f"{lv}, {t}" for lv in ("segmented", "full")
                 for t in ("detected in both", "unnormalised only", "detected in neither")]
        labels = [lb for lb in order if lb in handles]
        axes[0].legend([handles[lb] for lb in labels], labels, fontsize=9, loc="upper left")
        fig.tight_layout()
        self._save(fig, save_path)

    def synthetic_clustered(self, synth_c: pd.DataFrame, save_path: Path):
        """Fraction of trials with rho_Sigma > 1 and with permutation p < 0.05 for clustered
        segment sets (5 recordings x 10 segments) at several intraclass correlations."""
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for icc, g in synth_c.groupby("icc"):
            lab = rf"ICC $={icc:.2f}$ ($n_{{\mathrm{{eff}}}}={g.n_eff.iloc[0]:.0f}$)"
            axes[0].plot(g.m_over_sigma, g.P_rho_sigma_gt_1, marker="o", label=lab)
            axes[1].plot(g.m_over_sigma, g.P_perm_p_lt_005, marker="s", label=lab)
        axes[0].set_ylabel("Fraction of trials")
        axes[0].set_title(r"$\rho_\Sigma>1$", fontsize=14)
        axes[1].set_title(r"Permutation $p<0.05$", fontsize=14)
        for ax in axes:
            ax.axhline(0.05, color="0.5", ls=":", lw=1)
            ax.set_xlabel(r"True shift in units of the spread, $m/\sigma$")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, ls="--", alpha=0.4)
        axes[0].legend(fontsize=10)
        fig.tight_layout()
        self._save(fig, save_path)

    def synthetic_check(self, synth: pd.DataFrame, save_path: Path):
        """Fraction of synthetic trials with rho_Sigma > 1 (n = 5 and n = 50) and with a
        permutation p-value below 0.05 (n = 5), against the true shift m / sigma."""
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for n, g in synth.groupby("n_per_case"):
            ls = "--" if n == 5 else "-"
            ax.plot(g.m_over_sigma, g.P_rho_sigma_gt_1, ls=ls, marker="o",
                    label=rf"$\rho_\Sigma>1$, $n={n}$")
            if g.P_perm_p_lt_005.notna().any():
                ax.plot(g.m_over_sigma, g.P_perm_p_lt_005, ls=":", marker="s",
                        label=rf"permutation $p<0.05$, $n={n}$")
        ax.axhline(0.05, color="0.5", ls=":", lw=1)
        ax.set_xlabel(r"True shift in units of the spread, $m/\sigma$")
        ax.set_ylabel("Fraction of trials")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=11)
        ax.grid(True, ls="--", alpha=0.4)
        fig.tight_layout()
        self._save(fig, save_path)


# ---------------------------------------------------------------------------
# Self-tests (run from the notebooks; each checks one class in isolation)
# ---------------------------------------------------------------------------

def run_self_tests(verbose: bool = True) -> None:
    rng = np.random.default_rng(0)
    cfg = Config()   # production settings: 10 s at 48 kHz, nfft = 2^22

    # SESProcessor: amplitude-modulated carrier (1 + m cos(2 pi BPFO t)) sin(2 pi 3000 t), m = 0.5.
    # Its squared envelope is 1 + m^2/2 + 2m cos(w t) + (m^2/2) cos(2 w t), so with the 2/N scaling
    # the SES amplitudes are 2m = 1 at 1x BPFO and m^2/2 = 0.125 at 2x BPFO, for any signal length.
    t = np.arange(cfg.n_samples) / cfg.fs
    x = (1 + 0.5 * np.cos(2 * np.pi * cfg.bpfo_hz * t)) * np.sin(2 * np.pi * 3000 * t)
    sp = SESProcessor(cfg)
    a, f = sp.pick_peaks(sp.ses(x))
    assert abs(f[0] - cfg.bpfo_hz) <= cfg.half_band_hz and a[0] > a[1], "SES peak picking"
    assert abs(a[0] - 1.0) < 0.01 and abs(a[1] - 0.125) < 0.00125, ("SES absolute amplitude, full signal", a)
    a1, _ = sp.pick_peaks(sp.ses(x[: cfg.segment_len]))
    assert abs(a1[0] - 1.0) < 0.01 and abs(a1[1] - 0.125) < 0.00125, ("SES absolute amplitude, 1 s segment", a1)
    try:
        SESProcessor(Config(nfft=2 ** 16)).ses(x)
        raise AssertionError("nfft shorter than the signal was not rejected")
    except ValueError:
        pass

    # Geometry: degenerate sets give NaN, square of side 1 has D = 1
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert abs(Geometry.hull_dispersion(sq) - 1.0) < 1e-12, "hull area"
    assert np.isnan(Geometry.hull_dispersion(np.array([[0, 0], [0, 0], [1, 1]], float))), "degenerate hull"
    assert np.isnan(Geometry.hull_dispersion(np.array([[0, 0], [1, 1], [2, 2]], float))), "collinear hull"
    assert Geometry.screen_mask(sq, 100).all(), "no screening at 100 %"

    # Permutation: identical sets give p = 1; widely separated sets give the minimum p
    P = rng.normal(size=(5, 2))
    g = np.arange(5)
    p_same, n_perm = Inference.permutation_pvalue(P, g, P.copy(), g + 5)
    assert n_perm == 252 and p_same == 1.0, "permutation, identical sets"
    p_far, _ = Inference.permutation_pvalue(P + 100, g, P, g + 5)
    assert abs(p_far - 2 / 252) < 1e-12, "permutation, separated sets"

    # Variance components recover known values in a large balanced design
    a_, b_, c_ = 400, 4, 5
    y = (rng.normal(0, 2.0, (a_, 1, 1)) + rng.normal(0, 1.0, (a_, b_, 1)) + rng.normal(0, 0.5, (a_, b_, c_)))
    _, comps = VarianceComponents.nested_anova(y)
    assert abs(comps[0] - 4.0) < 1.5 and abs(comps[1] - 1.0) < 0.3 and abs(comps[2] - 0.25) < 0.05, comps
    # Normalised features: scaling the whole signal does not change A / rms2
    fx = FeatureExtractor(cfg)
    r1, _, _ = fx.recording_features(x)
    r3, _, _ = fx.recording_features(3.0 * x)
    assert abs(r3["A1"] / r1["A1"] - 9.0) < 1e-9, "SES scales with the square of the signal"
    assert abs(r3["A1"] / r3["rms2"] - r1["A1"] / r1["rms2"]) < 1e-12 * r1["A1"] / r1["rms2"], "normalisation"

    # Mahalanobis shift: equals the Euclidean shift for unit covariance, and the
    # vectorised relabelling reproduces the direct computation for the observed labelling
    Q1 = rng.normal(size=(500, 2))
    Q2 = rng.normal(size=(500, 2)) + np.array([1.0, 0.0])
    assert abs(Geometry.mahalanobis_shift(Q2, Q1) - Geometry.shift(Q2, Q1)) < 0.1, "Mahalanobis, unit covariance"
    A = rng.normal(size=(5, 2)); Bm = rng.normal(size=(5, 2)) + 1.0
    st = Inference.relabelled_stats([A[i:i + 1] for i in range(5)] + [Bm[i:i + 1] for i in range(5)], 5)
    assert abs(st["S"][0] - Geometry.shift(A, Bm)) < 1e-12, "relabelled S"
    assert abs(st["S_M"][0] - Geometry.mahalanobis_shift(A, Bm)) < 1e-9, "relabelled S_M"

    # Bias factor of D_Sigma agrees with a Monte Carlo estimate
    mc = np.mean([Geometry.cov_dispersion(rng.normal(size=(5, 2))) for _ in range(20000)])
    assert abs(mc - SmallSampleCheck.dsigma_bias_factor(5)) < 0.01, ("D_Sigma bias factor", mc)

    # Multiple-comparison adjustments on a small known example
    pv = np.array([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(SmallSampleCheck.holm(pv), [0.04, 0.09, 0.09, 0.5]), "Holm"
    assert np.allclose(SmallSampleCheck.bh(pv), [0.04, 0.0533333333, 0.0533333333, 0.5]), "BH"

    # Segment ICC: independent segments give ICC near 0, identical segments give 1
    Y0 = rng.normal(size=(200, 10))
    Y1 = np.repeat(rng.normal(size=(200, 1)), 10, axis=1) + 1e-9 * rng.normal(size=(200, 10))
    assert abs(SegmentDependence.icc_oneway(Y0)) < 0.05 and SegmentDependence.icc_oneway(Y1) > 0.999, "ICC"

    # Global F-test: no effects gives a p-value that is not systematically small
    y0 = rng.normal(size=(4, 4, 5))
    ft = GlobalTest.f_tests(y0)
    assert 0.0 <= ft["p_assembly"] <= 1.0 and 0.0 <= ft["p_test"] <= 1.0, "F-test p range"
    y4 = rng.normal(size=(4, 4, 5, 10))
    zz = GlobalTest._perm_assembly(y4, rng)
    assert np.allclose(np.sort(zz.reshape(4, -1), axis=1), np.sort(y4.reshape(4, -1), axis=1)), "permutation within session"

    # Pooled-covariance dispersion used in the bootstrap of rho_Sigma: equals the strict version for
    # full sets, and stays finite when one set has only two distinct points
    P1, P2 = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    assert abs(Geometry.pooled_cov_dispersion_any(P1, P2) - Geometry.pooled_cov_dispersion(P1, P2)) < 1e-12, "pooled any"
    P3 = np.array([P1[0], P1[0], P1[1], P1[1], P1[1]])
    assert np.isnan(Geometry.pooled_cov_dispersion(P3, P2)) and np.isfinite(Geometry.pooled_cov_dispersion_any(P3, P2)), "pooled two"

    # Vectorised S and S_M of the elongated synthetic check agree with the direct computation
    A = rng.normal(size=(5, 2)); Bm = rng.normal(size=(5, 2)) + 1.0
    S_v, SM_v = SyntheticCheck._perm_stats(np.vstack([Bm, A]), np.r_[np.ones(5), np.zeros(5)][None, :], 5)
    assert abs(S_v[0] - Geometry.shift(Bm, A)) < 1e-12 and abs(SM_v[0] - Geometry.mahalanobis_shift(Bm, A)) < 1e-9, "perm stats"
    if verbose:
        print("All self-tests passed.")
