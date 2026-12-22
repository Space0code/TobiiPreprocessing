"""Faster reusable preprocessing helpers for the Tobii feature pipeline.

The notebook ``preprocessing_fixed.ipynb`` uses this module to keep core logic
in importable functions while preserving timestamp values in milliseconds.
Frequency-like features are converted to per-second units in this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


FREQUENCY_KEYS = ("Blink_frequency", "Fixation_frequency", "Saccade_frequency")


def get_nan_features(window_df: pd.DataFrame) -> dict[str, float]:
    """Count and normalize NaN ratios for key ET signals in a dataframe slice."""

    check_nans_features = [
        "Saccade_bool",
        "Fixation_bool",
        "Blink_bool",
        "PupilSizeLeft",
        "PupilSizeRight",
        "GazePointX",
        "GazePointY",
        "Amplitude",
    ]
    nan_features: dict[str, float] = {}
    n_rows = window_df.shape[0]

    for feature in check_nans_features:
        if n_rows > 0 and feature in window_df.columns:
            nan_count = float(window_df[feature].isna().sum())
            nan_features[f"{feature}_NaN_count"] = nan_count
            nan_features[f"{feature}_NaN_fraction"] = nan_count / float(n_rows)
        else:
            nan_features[f"{feature}_NaN_count"] = np.nan
            nan_features[f"{feature}_NaN_fraction"] = np.nan

    return nan_features


def convert_frequency_features_to_per_second(
    features: dict[str, Any], timestamp_unit: str = "milliseconds"
) -> dict[str, Any]:
    """Convert known frequency keys to Hz while keeping timestamps unchanged."""

    converted = dict(features)
    if timestamp_unit != "milliseconds":
        return converted

    for key in FREQUENCY_KEYS:
        value = converted.get(key)
        if value is None:
            continue
        if isinstance(value, (int, float, np.floating)) and np.isfinite(value):
            converted[key] = float(value) * 1000.0

    return converted


def smooth_gaze_points(
    df: pd.DataFrame, window_len: int = 3, polyorder: int = 1
) -> pd.DataFrame:
    """Smooth gaze coordinates with Savitzky-Golay; skip when too short."""

    df_copy = df.copy()
    df_no_na = df_copy.dropna(subset=["GazePointX", "GazePointY"]).copy()
    if df_no_na.shape[0] < window_len:
        return df_copy
    if window_len % 2 == 0 or window_len <= polyorder:
        return df_copy

    df_no_na["GazePointX"] = savgol_filter(
        df_no_na["GazePointX"], window_length=window_len, polyorder=polyorder
    )
    df_no_na["GazePointY"] = savgol_filter(
        df_no_na["GazePointY"], window_length=window_len, polyorder=polyorder
    )

    df_copy.loc[df_no_na.index, "GazePointX"] = df_no_na["GazePointX"]
    df_copy.loc[df_no_na.index, "GazePointY"] = df_no_na["GazePointY"]
    return df_copy


def smooth_pupil_sizes(
    df: pd.DataFrame, window_len: int = 25, polyorder: int = 3
) -> pd.DataFrame:
    """Smooth bilateral pupil signals with Savitzky-Golay; skip when too short."""

    df_copy = df.copy()
    if "PupilValidityLeft" in df_copy.columns:
        df_copy.loc[df_copy["PupilValidityLeft"] == 0, "PupilSizeLeft"] = np.nan
    if "PupilValidityRight" in df_copy.columns:
        df_copy.loc[df_copy["PupilValidityRight"] == 0, "PupilSizeRight"] = np.nan

    df_no_na = df_copy.dropna(subset=["PupilSizeLeft", "PupilSizeRight"]).copy()
    if df_no_na.shape[0] < window_len:
        return df_copy
    if window_len % 2 == 0 or window_len <= polyorder:
        return df_copy

    df_no_na["PupilSizeLeft_savgol"] = savgol_filter(
        df_no_na["PupilSizeLeft"], window_length=window_len, polyorder=polyorder
    )
    df_no_na["PupilSizeRight_savgol"] = savgol_filter(
        df_no_na["PupilSizeRight"], window_length=window_len, polyorder=polyorder
    )
    df_copy.loc[df_no_na.index, "PupilSizeLeft"] = df_no_na["PupilSizeLeft_savgol"]
    df_copy.loc[df_no_na.index, "PupilSizeRight"] = df_no_na["PupilSizeRight_savgol"]
    return df_copy


def _build_union_mask(
    n_rows: int, start_indices: pd.Series, end_indices: pd.Series
) -> np.ndarray:
    """Build one boolean mask from overlapping half-open intervals [start, end)."""

    if n_rows <= 0:
        return np.zeros(0, dtype=bool)

    starts = pd.to_numeric(start_indices, errors="coerce").to_numpy()
    ends = pd.to_numeric(end_indices, errors="coerce").to_numpy()
    valid = np.isfinite(starts) & np.isfinite(ends)
    if not np.any(valid):
        return np.zeros(n_rows, dtype=bool)

    starts = np.clip(starts[valid].astype(np.int64), 0, n_rows)
    ends = np.clip(ends[valid].astype(np.int64), 0, n_rows)
    valid_len = ends > starts
    if not np.any(valid_len):
        return np.zeros(n_rows, dtype=bool)

    starts = starts[valid_len]
    ends = ends[valid_len]

    diff = np.zeros(n_rows + 1, dtype=np.int32)
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends, -1)
    return np.cumsum(diff[:-1]) > 0


def _mark_intervals_inclusive_sorted(
    timestamps: np.ndarray, intervals: list[tuple[float, float]]
) -> np.ndarray:
    """Mark timestamps that satisfy start <= t <= end for any interval."""

    n_rows = timestamps.shape[0]
    if n_rows == 0 or not intervals:
        return np.zeros(n_rows, dtype=bool)

    # Fallback to safe path for unexpected, non-monotonic timestamps.
    if np.any(timestamps[1:] < timestamps[:-1]):
        mask = np.zeros(n_rows, dtype=bool)
        for start, end in intervals:
            mask |= (timestamps >= start) & (timestamps <= end)
        return mask

    starts = np.array([it[0] for it in intervals], dtype=float)
    ends = np.array([it[1] for it in intervals], dtype=float)
    valid = np.isfinite(starts) & np.isfinite(ends) & (ends >= starts)
    if not np.any(valid):
        return np.zeros(n_rows, dtype=bool)

    starts = starts[valid]
    ends = ends[valid]
    start_idx = np.searchsorted(timestamps, starts, side="left")
    end_exclusive = np.searchsorted(timestamps, ends, side="right")
    keep = end_exclusive > start_idx
    if not np.any(keep):
        return np.zeros(n_rows, dtype=bool)

    diff = np.zeros(n_rows + 1, dtype=np.int32)
    np.add.at(diff, start_idx[keep], 1)
    np.add.at(diff, end_exclusive[keep], -1)
    return np.cumsum(diff[:-1]) > 0


def load_tobii_segmentation(segmentation_file_path: str | Path) -> pd.DataFrame:
    """Load segmentation CSV and keep only Tobii modality rows."""

    segmentation_file = pd.read_csv(segmentation_file_path)
    if "Modality" not in segmentation_file.columns:
        return segmentation_file
    return segmentation_file[segmentation_file["Modality"] == "tobii"].copy()


def _compute_event_and_pupil_features(
    df_slice: pd.DataFrame,
    window_start_time: float,
    window_end_time: float,
    max_time_gap: int,
    max_saccade_duration: int,
) -> dict[str, Any]:
    """Compute blink/fixation/saccade/pupil features for one dataframe slice."""

    from blinks import getBlinksVectorized, getBlinkFeatures
    from pupil_metrics import getPupilFeatures
    from saccades_and_fixations import (
        calculate_saccades_and_fixations,
        calculate_saccades_from_idt_fixations,
        getFixationFeatures,
        getSaccadeFeatures,
    )

    row_features: dict[str, Any] = {}

    blinks = getBlinksVectorized(df_slice, max_duration=max_time_gap)
    blink_features = getBlinkFeatures(blinks, window_start_time, window_end_time)
    row_features.update(convert_frequency_features_to_per_second(blink_features))

    _, fixations = calculate_saccades_and_fixations(
        df_slice,
        window_start_time,
        window_end_time,
        algorithm="I-DT",
        max_time_gap=max_time_gap,
    )
    if fixations:
        fixation_features = getFixationFeatures(fixations, window_start_time, window_end_time)
        row_features.update(convert_frequency_features_to_per_second(fixation_features))

    saccades = calculate_saccades_from_idt_fixations(
        df_slice,
        fixations,
        blinks,
        window_start_time,
        window_end_time,
        max_saccade_duration=max_saccade_duration,
    )
    saccade_features = getSaccadeFeatures(saccades, window_start_time, window_end_time)
    row_features.update(convert_frequency_features_to_per_second(saccade_features))

    pupil_features = getPupilFeatures(
        df_slice["TimeStamp"], df_slice["PupilSizeLeft"], df_slice["PupilSizeRight"]
    )
    row_features.update(pupil_features)

    return row_features


def compute_subject_features_and_processed_dfs(
    dfs_clean: dict[str, pd.DataFrame],
    max_time_gap: int = 400,
    max_saccade_duration: int = 400,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute subject-global features and add bool/fixation columns to each df."""

    from blinks import getBlinksVectorized
    from saccades_and_fixations import (
        calculate_saccades_and_fixations,
        calculate_saccades_from_idt_fixations,
        getFixationFeatures,
        getSaccadeFeatures,
    )

    subject_rows: list[dict[str, Any]] = []
    updated_dfs: dict[str, pd.DataFrame] = {}

    for subject, df in dfs_clean.items():
        if df.empty:
            continue

        df_subject = df.copy()
        df_start_time = float(df_subject["TimeStamp"].iloc[0])
        df_end_time = float(df_subject["TimeStamp"].iloc[-1])

        row: dict[str, Any] = {
            "Filename": f"{subject}.csv",
            "Subject": subject,
            "Start_time": df_start_time,
            "End_time": df_end_time,
            "Duration": df_end_time - df_start_time,
        }
        row.update(get_nan_features(df_subject))

        blinks = getBlinksVectorized(df_subject, max_duration=max_time_gap)
        from blinks import getBlinkFeatures

        row.update(
            convert_frequency_features_to_per_second(
                getBlinkFeatures(blinks, df_start_time, df_end_time)
            )
        )

        ts_values = df_subject["TimeStamp"].to_numpy()
        blink_mask = _mark_intervals_inclusive_sorted(ts_values, blinks)
        df_subject["Blink_bool"] = blink_mask.astype(np.int8)

        _, fixations = calculate_saccades_and_fixations(
            df_subject,
            df_start_time,
            df_end_time,
            algorithm="I-DT",
            max_time_gap=max_time_gap,
        )

        df_subject["Fixation_bool"] = 0
        if fixations:
            fixation_features = getFixationFeatures(fixations, df_start_time, df_end_time)
            row.update(convert_frequency_features_to_per_second(fixation_features))

            fix_starts = fixations["Fixation_StartTime"]
            fix_ends = fixations["Fixation_EndTime"]
            fix_intervals = list(zip(fix_starts, fix_ends))
            fix_mask = _mark_intervals_inclusive_sorted(ts_values, fix_intervals)
            df_subject["Fixation_bool"] = fix_mask.astype(np.int8)

            fix_df = pd.DataFrame(fixations)
            for _, fix_row in fix_df.iterrows():
                in_range = (df_subject["TimeStamp"] >= fix_row["Fixation_StartTime"]) & (
                    df_subject["TimeStamp"] <= fix_row["Fixation_EndTime"]
                )
                df_subject.loc[in_range, fix_df.columns] = fix_row.values

        saccades = calculate_saccades_from_idt_fixations(
            df_subject,
            fixations,
            blinks,
            df_start_time,
            df_end_time,
            max_saccade_duration=max_saccade_duration,
        )

        saccade_features = getSaccadeFeatures(saccades, df_start_time, df_end_time)
        row.update(convert_frequency_features_to_per_second(saccade_features))

        saccade_intervals = [(sac_start, sac_end) for sac_start, sac_end, _ in saccades]
        sacc_mask = _mark_intervals_inclusive_sorted(ts_values, saccade_intervals)
        df_subject["Saccade_bool"] = sacc_mask.astype(np.int8)

        from pupil_metrics import getPupilFeatures

        row.update(
            getPupilFeatures(
                df_subject["TimeStamp"],
                df_subject["PupilSizeLeft"],
                df_subject["PupilSizeRight"],
            )
        )

        subject_rows.append(row)
        updated_dfs[subject] = df_subject

    return pd.DataFrame(subject_rows), updated_dfs


def compute_task_features_from_segmentation(
    dfs_clean: dict[str, pd.DataFrame],
    segmentation_df: pd.DataFrame,
    max_time_gap: int = 400,
    max_saccade_duration: int = 400,
) -> pd.DataFrame:
    """Compute subject+label task-global features using segmentation intervals."""

    seg = segmentation_df.copy()
    if "Modality" in seg.columns:
        seg = seg[seg["Modality"] == "tobii"].copy()

    task_rows: list[dict[str, Any]] = []
    grouped_by_file = seg.groupby("Filename", dropna=True)

    for filename, seg_file in grouped_by_file:
        subject = str(filename).replace(".csv", "")
        if subject not in dfs_clean:
            continue
        df_subject = dfs_clean[subject]

        for label, seg_label in seg_file.groupby("Label", dropna=True):
            mask = _build_union_mask(
                n_rows=df_subject.shape[0],
                start_indices=seg_label["Start_i"],
                end_indices=seg_label["End_i"],
            )
            if not np.any(mask):
                continue

            df_task = df_subject.loc[mask].copy()
            if df_task.empty:
                continue

            df_start_time = float(df_task["TimeStamp"].iloc[0])
            df_end_time = float(df_task["TimeStamp"].iloc[-1])
            row: dict[str, Any] = {
                "Filename": str(filename),
                "Subject": subject,
                "Label": label,
                "Start_time": df_start_time,
                "End_time": df_end_time,
                "Duration": df_end_time - df_start_time,
            }
            row.update(get_nan_features(df_task))
            row.update(
                _compute_event_and_pupil_features(
                    df_slice=df_task,
                    window_start_time=df_start_time,
                    window_end_time=df_end_time,
                    max_time_gap=max_time_gap,
                    max_saccade_duration=max_saccade_duration,
                )
            )

            task_rows.append(row)

    return pd.DataFrame(task_rows)


def compute_window_features_from_segmentation(
    segmentation_df: pd.DataFrame,
    processed_data_path: str | Path,
    subject_features_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute window-level features from processed data and segmentation rows."""

    from blinks import calculate_blinks_from_bools, getBlinkFeatures
    from pupil_metrics import getPupilFeatures
    from saccades_and_fixations import (
        calculate_saccades_from_bools,
        getFixationFeatures,
        getSaccadeFeatures,
        get_fixations_from_bools,
    )

    seg = segmentation_df.copy()
    if "Modality" in seg.columns:
        seg = seg[seg["Modality"] == "tobii"].copy()
    seg = seg.rename(
        columns={
            "Win len": "Win_len",
            "Overlap Percent": "Overlap_Percent",
            "Assumed fs": "Assumed_fs",
        }
    )

    processed_path = Path(processed_data_path)
    subject_cache: dict[str, pd.DataFrame] = {}
    subject_fix_cols: dict[str, list[str]] = {}
    feature_rows: list[dict[str, Any]] = []

    exclude_from_global = {
        "Unnamed: 0",
        "Filename",
        "Subject",
        "Start_time",
        "End_time",
        "Duration",
        "Label",
    }
    global_by_subject: dict[str, dict[str, Any]] = {}
    for _, subj_row in subject_features_df.iterrows():
        subject_key = str(subj_row.get("Subject", ""))
        if subject_key == "":
            continue
        feats = {
            col: value
            for col, value in subj_row.to_dict().items()
            if col not in exclude_from_global
        }
        global_by_subject[subject_key] = feats

    seg_rows = list(seg.itertuples(index=False))
    for row in seg_rows:
        filename = str(row.Filename)
        if filename not in subject_cache:
            file_path = processed_path / filename
            if not file_path.exists():
                subject_cache[filename] = pd.DataFrame()
                subject_fix_cols[filename] = []
            else:
                df_loaded = pd.read_csv(file_path, sep=",")
                fixation_columns = [col for col in df_loaded.columns if "Fixation_" in col]
                required_cols = [
                    "TimeStamp",
                    "GazePointX",
                    "GazePointY",
                    "PupilSizeLeft",
                    "PupilSizeRight",
                    "Amplitude",
                    "Blink_bool",
                    "Saccade_bool",
                    "Fixation_bool",
                ] + fixation_columns
                required_cols = list(dict.fromkeys(required_cols))
                existing_cols = [col for col in required_cols if col in df_loaded.columns]
                subject_cache[filename] = df_loaded[existing_cols]
                subject_fix_cols[filename] = fixation_columns

        subject_df = subject_cache[filename]
        start_indx = int(row.Start_i)
        end_indx = int(row.End_i)
        window_df = subject_df.iloc[start_indx:end_indx].copy()

        row_features: dict[str, Any] = {
            "Subject": filename,
            "Filename": filename,
            "Label": row.Label,
            "Index_start": start_indx,
            "Index_end": end_indx,
            "Win len": getattr(row, "Win_len", np.nan),
            "Overlap Percent": getattr(row, "Overlap_Percent", np.nan),
            "Fs": getattr(row, "Assumed_fs", np.nan),
        }

        if window_df.empty:
            row_features["Time_start"] = np.nan
            row_features["Time_end"] = np.nan
            feature_rows.append(row_features)
            continue

        window_start_time = float(window_df["TimeStamp"].iloc[0])
        window_end_time = float(window_df["TimeStamp"].iloc[-1])
        row_features["Time_start"] = window_start_time
        row_features["Time_end"] = window_end_time
        row_features.update(get_nan_features(window_df))

        for bool_col in ("Blink_bool", "Saccade_bool", "Fixation_bool"):
            if bool_col not in window_df.columns:
                window_df[bool_col] = 0

        blink_bools = window_df["Blink_bool"].fillna(0).astype(bool)
        saccade_bools = window_df["Saccade_bool"].fillna(0).astype(bool)

        blinks = calculate_blinks_from_bools(window_df, blink_bools)
        blink_features = getBlinkFeatures(blinks, window_start_time, window_end_time)

        if subject_fix_cols[filename]:
            fix_source = window_df
        else:
            fix_source = window_df.assign(Fixation_bool=window_df["Fixation_bool"].fillna(0))
        fixations = get_fixations_from_bools(fix_source)
        fixation_features: dict[str, Any] = {}
        if (
            fixations
            and "Fixation_StartTime" in fixations
            and len(fixations["Fixation_StartTime"]) > 0
        ):
            fixation_features = getFixationFeatures(
                fixations, window_start_time, window_end_time
            )

        saccades = calculate_saccades_from_bools(window_df, saccade_bools)
        saccade_features = getSaccadeFeatures(saccades, window_start_time, window_end_time)

        window_features: dict[str, Any] = {}
        window_features.update(
            convert_frequency_features_to_per_second(blink_features)
        )
        window_features.update(
            convert_frequency_features_to_per_second(fixation_features)
        )
        window_features.update(
            convert_frequency_features_to_per_second(saccade_features)
        )
        window_features.update(
            getPupilFeatures(
                window_df["TimeStamp"],
                window_df["PupilSizeLeft"],
                window_df["PupilSizeRight"],
            )
        )

        row_features.update(window_features)

        subject_key = str(getattr(row, "Subject", "")).replace(".csv", "")
        global_features = global_by_subject.get(subject_key)
        if global_features:
            for key, value in global_features.items():
                row_features[f"{key}_subj_global"] = value

            for key, value in window_features.items():
                if key in global_features:
                    global_value = global_features[key]
                    if np.isscalar(value) and np.isscalar(global_value):
                        row_features[f"{key}_subj_rel"] = value - global_value

        feature_rows.append(row_features)

    return pd.DataFrame(feature_rows)
