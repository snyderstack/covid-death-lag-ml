"""Second, independent lag estimate: match case-wave peaks to death-wave peaks.

Credit: the wave detector and the peak-pairing rule below are copied from
Caden Snyder's COVID-19 county dashboard
(https://github.com/snyderstack/covid_dashboard):
    wave_analysis.py : SENSITIVITY_PRESETS["standard"], DEATH_MA_WINDOW,
                       DEATH_PRESET_OVERRIDES["standard"],
                       estimate_optimal_smoothing, smooth_series,
                       _death_peak_significant, _estimate_epidemic_baseline,
                       _detect_epidemic_regions, _trim_wave_bounds,
                       _refine_region_onset, _split_regions_at_valleys,
                       find_waves (region-based path only)
    lag_analysis.py  : MAX_LEAD_DAYS, pair_case_death_waves, and the
                       smoothing choices of analyze_county_lag
Only the code path that the dashboard's Time Lag tab uses is copied: the
"standard" sensitivity preset, region-based detection, and peak pairing. The
algorithm logic is unchanged; diagnostics, the legacy prominence path, and
wave-significance scoring were left out because the lag does not depend on them.

How a county's lag is computed here (``peak_lag``):
1. Detect case waves (cases smoothed with the dashboard's automatic window,
   usually 7 days) and death waves (deaths smoothed over 21 days) on the full
   series, exactly as the dashboard does.
2. Pair each case peak with the nearest unused death peak between 21 days
   before and 90 days after it (dashboard defaults).
3. Keep the pairs whose case peak falls in [start, end] and report the median
   of their lags.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson as _poisson

# ----------------------------------------------------- copied from wave_analysis.py

STANDARD_PRESET: Dict = {
    "baseline_window":        42,
    "baseline_percentile":    10,
    "baseline_smooth_window": 21,
    "elevation_threshold_rel": 0.30,
    "elevation_threshold_abs": 2.0,
    "min_region_duration":    14,
    "region_merge_gap":       35,
    "valley_split_pct":       0.60,
    "peak_significance_mult": 2.5,
    "onset_lookback":         28,
}

DEATH_MA_WINDOW = 21

DEATH_OVERRIDES_STANDARD: Dict = {
    "elevation_threshold_abs": 0.1,
    "poisson_alpha":           1e-3,
    "min_expected_deaths":     1.0,
    "baseline_window":         168,
    "baseline_smooth_window":  84,
    "min_region_duration":     21,
}

WAVE_BOUNDARY_FRAC = 0.10
WAVE_BOUNDARY_SUSTAIN_DAYS = 5


def estimate_optimal_smoothing(daily_values: np.ndarray, windows: List[int] = None) -> int:
    """Pick a moving-average window: widen only while variance drops by >15%."""
    if windows is None:
        windows = [3, 5, 7, 14]
    clean = np.clip(np.nan_to_num(daily_values, nan=0.0), 0, None)
    if np.sum(clean > 0) < max(windows) * 2:
        return windows[0]
    prev_var = None
    chosen = windows[0]
    for w in windows:
        smoothed = np.convolve(clean, np.ones(w) / w, mode="same")
        var = float(np.var(smoothed))
        if prev_var is not None and prev_var > 0:
            if (prev_var - var) / prev_var < 0.15:
                break
        chosen = w
        prev_var = var
    return chosen


def smooth_series(daily_values: np.ndarray, ma_window: int) -> np.ndarray:
    """Centered moving average; NaN treated as 0; incomplete ends set to 0."""
    filled = np.nan_to_num(np.asarray(daily_values, dtype=float), nan=0.0)
    smoothed = np.convolve(filled, np.ones(ma_window) / ma_window, mode="same")
    half = ma_window // 2
    smoothed[:half] = 0.0
    smoothed[len(smoothed) - half:] = 0.0
    return smoothed


def _death_peak_significant(smoothed_val, baseline_val, ma_window, preset) -> bool:
    """Poisson count test plus relative rise, for death-wave peaks."""
    observed = round(smoothed_val * ma_window)
    expected = max(baseline_val * ma_window, preset["min_expected_deaths"])
    p_value = float(_poisson.sf(observed - 1, expected))
    relative_ok = (smoothed_val - baseline_val) >= (
        preset["peak_significance_mult"] * preset["elevation_threshold_rel"] * baseline_val
    )
    return p_value < preset["poisson_alpha"] and relative_ok


def _estimate_epidemic_baseline(smoothed, window=42, percentile=10, smooth_window=21):
    """Rolling low percentile over a centered window, then smoothed."""
    n = len(smoothed)
    hw = window // 2
    baseline = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - hw)
        hi = min(n, i + hw + 1)
        baseline[i] = np.percentile(smoothed[lo:hi], percentile)
    if smooth_window > 1 and n > smooth_window:
        kernel = np.ones(smooth_window) / smooth_window
        baseline = np.convolve(baseline, kernel, mode="same")
    return np.clip(baseline, 0.0, None)


def _detect_epidemic_regions(smoothed, baseline, threshold_rel=0.30, threshold_abs=2.0,
                             min_duration=14, merge_gap=35) -> List[Tuple[int, int]]:
    """Runs where the signal exceeds baseline by a relative + absolute margin."""
    n = len(smoothed)
    elevation_required = baseline * threshold_rel + threshold_abs
    above = smoothed > (baseline + elevation_required)
    runs: List[List[int]] = []
    i = 0
    while i < n:
        if above[i]:
            j = i + 1
            while j < n and above[j]:
                j += 1
            runs.append([i, j - 1])
            i = j
        else:
            i += 1
    if not runs:
        return []
    merged = [runs[0]]
    for r in runs[1:]:
        if r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    return [(s, e) for s, e in merged if (e - s + 1) >= min_duration]


def _trim_wave_bounds(smoothed, baseline, start, end, peak_idx,
                      frac=WAVE_BOUNDARY_FRAC, sustain=WAVE_BOUNDARY_SUSTAIN_DAYS):
    """Trim a wave's start/end to its own rise and fall."""
    base_ref = float(np.min(baseline[start: end + 1]))
    elev = smoothed - base_ref
    peak_elev = float(elev[peak_idx])
    if peak_elev <= 0:
        return start, end
    level = frac * peak_elev
    new_start = start
    quiet = 0
    for i in range(peak_idx, start - 1, -1):
        if elev[i] < level:
            quiet += 1
            if quiet >= sustain:
                new_start = i + sustain
                break
        else:
            quiet = 0
    new_end = end
    quiet = 0
    for i in range(peak_idx, end + 1):
        if elev[i] < level:
            quiet += 1
            if quiet >= sustain:
                new_end = i - sustain
                break
        else:
            quiet = 0
    new_start = max(start, min(new_start, peak_idx))
    new_end = min(end, max(new_end, peak_idx))
    return new_start, new_end


def _refine_region_onset(smoothed, region_start, lookback=28) -> int:
    """Walk back to the start of the sustained rise."""
    search_start = max(0, region_start - lookback)
    if search_start >= region_start:
        return region_start
    window_slice = smoothed[search_start: region_start + 1]
    if len(window_slice) < 2:
        return region_start
    deriv = np.diff(window_slice)
    onset_offset = 0
    for j in range(len(deriv) - 1, -1, -1):
        if deriv[j] <= 0:
            onset_offset = j + 1
            break
    return search_start + onset_offset


def _split_regions_at_valleys(regions, smoothed, baseline, valley_split_pct=0.60,
                              min_sub_duration=14, threshold_abs=2.0):
    """Split a region at deep, sustained internal valleys."""
    if valley_split_pct <= 0 or not regions:
        return regions
    result: List[Tuple[int, int]] = []
    hw = max(min_sub_duration // 2, 3)
    min_trough_days = max(min_sub_duration, 10)
    elevation_full = smoothed - baseline
    for s, e in regions:
        region = elevation_full[s: e + 1]
        n_reg = len(region)
        if n_reg < min_sub_duration * 2 + 1:
            result.append((s, e))
            continue
        region_max = float(np.max(region))
        sig_floor = max(region_max * 0.10, threshold_abs * 3.0)
        peak_idxs: List[int] = []
        for i in range(hw, n_reg - hw):
            lo, hi = max(0, i - hw), min(n_reg, i + hw + 1)
            if region[i] == float(np.max(region[lo:hi])) and region[i] > sig_floor:
                if not peak_idxs or (i - peak_idxs[-1]) >= min_sub_duration:
                    peak_idxs.append(i)
        if len(peak_idxs) < 2:
            result.append((s, e))
            continue
        sub_start = s
        for j in range(len(peak_idxs) - 1):
            pk1_loc = peak_idxs[j]
            pk2_loc = peak_idxs[j + 1]
            valley_slice = region[pk1_loc: pk2_loc + 1]
            valley_elev = float(valley_slice.min())
            split_at_local = pk1_loc + int(np.argmin(valley_slice))
            split_at_abs = s + split_at_local
            lower_elev = min(float(region[pk1_loc]), float(region[pk2_loc]))
            split_level = lower_elev * (1.0 - valley_split_pct)
            deep_rel = valley_elev < split_level
            deep_abs = (lower_elev - valley_elev) >= 2.0 * threshold_abs
            below = valley_slice < split_level
            longest_run = run = 0
            for flag in below:
                run = run + 1 if flag else 0
                longest_run = max(longest_run, run)
            sustained = longest_run >= min_trough_days
            if deep_rel and deep_abs and sustained:
                left_dur = split_at_abs - sub_start + 1
                if left_dur >= min_sub_duration:
                    result.append((sub_start, split_at_abs))
                    sub_start = split_at_abs + 1
        final_dur = e - sub_start + 1
        if final_dur >= min_sub_duration:
            result.append((sub_start, e))
        elif result:
            result[-1] = (result[-1][0], e)
        else:
            result.append((s, e))
    return result


def find_waves(daily_values: np.ndarray, ma_window: int = 7, series: str = "cases",
               count_unit: float = 1.0) -> List[Dict]:
    """Region-based wave detection with the "standard" preset.

    Returns a list of dicts with peak_index, peak_value, start_index, end_index.
    """
    daily_values = np.asarray(daily_values, dtype=float)
    valid_mask = ~np.isnan(daily_values)
    if valid_mask.sum() < ma_window + 2:
        return []
    smoothed = smooth_series(daily_values, ma_window)
    if smoothed.max() == 0:
        return []

    preset = dict(STANDARD_PRESET)
    if series == "deaths":
        preset.update(DEATH_OVERRIDES_STANDARD)
    counts = smooth_series(np.round(daily_values / count_unit, 6), ma_window)

    baseline = _estimate_epidemic_baseline(
        counts, window=preset["baseline_window"],
        percentile=preset["baseline_percentile"],
        smooth_window=preset["baseline_smooth_window"],
    )
    raw_regions = _detect_epidemic_regions(
        counts, baseline,
        threshold_rel=preset["elevation_threshold_rel"],
        threshold_abs=preset["elevation_threshold_abs"],
        min_duration=preset["min_region_duration"],
        merge_gap=preset["region_merge_gap"],
    )
    raw_regions = _split_regions_at_valleys(
        raw_regions, counts, baseline,
        valley_split_pct=preset["valley_split_pct"],
        min_sub_duration=preset["min_region_duration"],
        threshold_abs=preset["elevation_threshold_abs"],
    )
    if not raw_regions:
        return []

    waves: List[Dict] = []
    prev_end = 0
    for s, e in raw_regions:
        refined_s = _refine_region_onset(counts, s, preset["onset_lookback"])
        refined_s = max(refined_s, prev_end)
        prev_end = e + 1
        region_slice = counts[refined_s: e + 1]
        if len(region_slice) == 0:
            continue
        peak_idx = refined_s + int(np.argmax(region_slice))
        raw_val = daily_values[peak_idx]
        peak_value = float(raw_val) if (not np.isnan(raw_val) and raw_val > 0) \
            else float(smoothed[peak_idx])
        wave_start, wave_end = _trim_wave_bounds(counts, baseline, refined_s, e, peak_idx)
        waves.append({"peak_index": peak_idx, "peak_value": peak_value,
                      "start_index": wave_start, "end_index": wave_end})

    kept: List[Dict] = []
    for w in waves:
        idx = w["peak_index"]
        if series == "deaths":
            significant = _death_peak_significant(
                float(counts[idx]), float(baseline[idx]), ma_window, preset)
        else:
            elevation = float(counts[idx] - baseline[idx])
            required = preset["peak_significance_mult"] * (
                baseline[idx] * preset["elevation_threshold_rel"]
                + preset["elevation_threshold_abs"])
            significant = elevation >= required
        if significant:
            kept.append(w)
    return kept


# ----------------------------------------------------- copied from lag_analysis.py

MAX_LEAD_DAYS = 21


def pair_case_death_waves(case_peaks, death_peaks, max_lag_days=90,
                          max_lead_days=MAX_LEAD_DAYS):
    """Pair each case peak (chronologically) with the nearest unused death peak
    with -max_lead_days <= lag <= max_lag_days, not before the case wave's start.

    Returns a list of (case_index, death_index, lag_days).
    """
    def _start(p):
        s = p.get("wave_start", p.get("start_date"))
        return pd.Timestamp(s) if s is not None else None

    case_order = sorted(range(len(case_peaks)),
                        key=lambda i: pd.Timestamp(case_peaks[i]["peak_date"]))
    used = set()
    pairs = []
    for i in case_order:
        cp_date = pd.Timestamp(case_peaks[i]["peak_date"])
        cp_start = _start(case_peaks[i])
        best = None
        for j, dp in enumerate(death_peaks):
            if j in used:
                continue
            dp_date = pd.Timestamp(dp["peak_date"])
            lag = (dp_date - cp_date).days
            if not (-max_lead_days <= lag <= max_lag_days):
                continue
            if cp_start is not None and dp_date < cp_start:
                continue
            key = (abs(lag), -lag)
            if best is None or key < best[0]:
                best = (key, j, lag)
        if best is not None:
            used.add(best[1])
            pairs.append((i, best[1], best[2]))
    return pairs


# ----------------------------------------------------- written for this project


def _peaks(waves: List[Dict], dates: pd.DatetimeIndex) -> List[Dict]:
    return [{"peak_date": dates[w["peak_index"]],
             "wave_start": dates[w["start_index"]]} for w in waves]


def matched_peaks(cases_per100k: pd.Series, deaths_per100k: pd.Series,
                  population: float, max_lag_days: int = 90) -> pd.DataFrame:
    """All matched (case peak, death peak) pairs for one county, full series.

    Mirrors the dashboard's analyze_county_lag: automatic case smoothing,
    21-day death smoothing, "standard" sensitivity, detection on counts.
    Returns a DataFrame with case_peak_date, death_peak_date, lag_days.
    """
    dates = pd.DatetimeIndex(cases_per100k.index)
    c = cases_per100k.to_numpy(dtype=float)
    d = deaths_per100k.to_numpy(dtype=float)
    unit = 100_000 / population
    case_ma = estimate_optimal_smoothing(c)
    case_peaks = _peaks(find_waves(c, case_ma, "cases", unit), dates)
    death_peaks = _peaks(find_waves(d, DEATH_MA_WINDOW, "deaths", unit), dates)
    rows = [
        {"case_peak_date": case_peaks[i]["peak_date"],
         "death_peak_date": death_peaks[j]["peak_date"], "lag_days": lag}
        for i, j, lag in pair_case_death_waves(case_peaks, death_peaks, max_lag_days)
    ]
    out = pd.DataFrame(rows, columns=["case_peak_date", "death_peak_date", "lag_days"])
    return out.sort_values("case_peak_date").reset_index(drop=True)


def peak_lag(cases_per100k: pd.Series, deaths_per100k: pd.Series, population: float,
             start=None, end=None, max_lag_days: int = 90):
    """Median lag of matched peak pairs whose case peak is in [start, end].

    Returns (median_lag_days or nan, number_of_pairs_used).
    """
    pairs = matched_peaks(cases_per100k, deaths_per100k, population, max_lag_days)
    lo = pd.Timestamp(start) if start is not None else pd.Timestamp.min
    hi = pd.Timestamp(end) if end is not None else pd.Timestamp.max
    # TEMPORARY: waves are detected on the full series (as in the dashboard) and
    # a pair counts for the period if its *case* peak is inside it; with more
    # than one pair the median lag is used. See HANDOFF.md open questions.
    sel = pairs[(pairs["case_peak_date"] >= lo) & (pairs["case_peak_date"] <= hi)]
    if sel.empty:
        return np.nan, 0
    return float(sel["lag_days"].median()), int(len(sel))
