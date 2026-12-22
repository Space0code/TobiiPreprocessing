"""Raw Tobii Pro Spark recordings -> eye-tracking feature tables (one command).

Runs the same pipeline as scripts_large/preprocessing_pipeline_faster.py and its notebook:
clean invalid samples -> gaze outlier handling -> Savitzky-Golay smoothing -> blinks, I-DT fixations
and saccades -> blink/fixation/saccade/pupil/missing-data features.

Usage:
    python compute_features.py RAW_FILE_OR_DIR [...] --out OUT_DIR [--window 3 --overlap 0.25]
    python compute_features.py RAW_DIR --out OUT_DIR --segments segments.csv

Inputs: Tobii exports as .tsv (header block until the "TimeStamp" line) or .csv, with columns
TimeStamp (or timestamp), GazePointX/Y, ValidityLeft/Right, PupilSizeLeft/Right, optional Label.
Timestamps in seconds are converted to ms (auto-detected; override with --time-unit).

Outputs in OUT_DIR:
    subject_features.csv   one row per recording
    window_features.csv    one row per window; *_subj_global and *_subj_rel columns relate it to its recording
    task_features.csv      one row per recording and label (only with --segments)
    processed/<name>.csv   cleaned signal with Blink_bool, Fixation_bool, Saccade_bool and fixation columns

Written by Claude
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "scripts2"), str(ROOT / "scripts_large")]

from filtering import deal_with_gaze_outliers  # noqa: E402
from tobii_tsv_to_pandasdf import find_line_starting_with  # noqa: E402
import preprocessing_pipeline_faster as pp  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # scipy moments on near-constant or empty windows

MAX_TIME_GAP = 400  # ms: max blink duration and max gap inside a fixation
MAX_SACCADE_DURATION = 400  # ms


def find_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix in (".tsv", ".csv"))
        else:
            files.append(p)
    return files


def load_raw(path: Path, time_unit: str) -> pd.DataFrame:
    if path.suffix == ".tsv":
        start = find_line_starting_with(path, "TimeStamp")
        df = pd.read_csv(path, sep="\t", skiprows=max(start - 1, 0))
    else:
        df = pd.read_csv(path)
    df = df.rename(columns={"timestamp": "TimeStamp", "label": "Label"})
    df = df.drop(columns=["Event"], errors="ignore")

    # invalid samples -> NaN (both eyes invalid: whole row; one eye invalid: that eye's columns)
    both = (df["ValidityLeft"] == 0) & (df["ValidityRight"] == 0)
    df.loc[both, df.columns != "TimeStamp"] = np.nan
    for side in ("Left", "Right"):
        cols = df.columns[df.columns.str.contains(side, case=False)]
        df.loc[df[f"Validity{side}"] == 0, cols] = np.nan

    df["TimeStamp"] = df["TimeStamp"].astype(float)
    if time_unit == "auto":
        time_unit = "s" if df["TimeStamp"].diff().median() < 1 else "ms"
    if time_unit == "s":
        df["TimeStamp"] *= 1000.0
    return df.reset_index(drop=True)


def sliding_windows(processed: dict[str, pd.DataFrame], win_s: float, overlap: float) -> pd.DataFrame:
    """Segmentation rows (Start_i/End_i) for fixed-length time windows, in the format the pipeline reads."""
    rows = []
    step_ms = win_s * 1000 * (1 - overlap)
    for name, df in processed.items():
        ts = df["TimeStamp"].to_numpy()
        fs = 1000 / np.nanmedian(np.diff(ts))
        t = ts[0]
        while t + win_s * 1000 <= ts[-1]:
            i0, i1 = np.searchsorted(ts, [t, t + win_s * 1000])
            label = df["Label"].iloc[i0:i1].mode() if "Label" in df else pd.Series(dtype=object)
            rows.append({
                "Filename": f"{name}.csv", "Subject": name, "Label": label.iloc[0] if len(label) else "",
                "Start_i": i0, "End_i": i1, "Win_len": win_s, "Overlap_Percent": overlap * 100,
                "Assumed_fs": round(fs, 1),
            })
            t += step_ms
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="raw Tobii .tsv/.csv files or folders")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--window", type=float, default=3.0, help="window length in s (default 3)")
    ap.add_argument("--overlap", type=float, default=0.25, help="window overlap fraction (default 0.25)")
    ap.add_argument("--segments", type=Path, help="segmentation CSV (Filename, Label, Start_i, End_i, ...) instead of sliding windows")
    ap.add_argument("--time-unit", choices=["auto", "s", "ms"], default="auto")
    args = ap.parse_args()

    files = find_inputs(args.inputs)
    if not files:
        sys.exit("No .tsv/.csv files found.")
    args.out.mkdir(parents=True, exist_ok=True)
    proc_dir = args.out / "processed"
    proc_dir.mkdir(exist_ok=True)

    clean: dict[str, pd.DataFrame] = {}
    for f in files:
        print(f"cleaning {f}")
        df = deal_with_gaze_outliers(load_raw(f, args.time_unit), z_scores_thresh=2)
        clean[f.stem] = pp.smooth_pupil_sizes(pp.smooth_gaze_points(df, 3, 1), 25, 3)

    print("events + recording-level features")
    subject_feats, processed = pp.compute_subject_features_and_processed_dfs(
        clean, max_time_gap=MAX_TIME_GAP, max_saccade_duration=MAX_SACCADE_DURATION)
    subject_feats.to_csv(args.out / "subject_features.csv", index=False)
    for name, df in processed.items():
        df.to_csv(proc_dir / f"{name}.csv", index=False)

    if args.segments:
        seg = pp.load_tobii_segmentation(args.segments)
        pp.compute_task_features_from_segmentation(
            processed, seg, MAX_TIME_GAP, MAX_SACCADE_DURATION
        ).to_csv(args.out / "task_features.csv", index=False)
    else:
        seg = sliding_windows(processed, args.window, args.overlap)

    print(f"window features ({len(seg)} windows)")
    win = pp.compute_window_features_from_segmentation(seg, proc_dir, subject_feats)
    win.dropna(axis=1, how="all").to_csv(args.out / "window_features.csv", index=False)
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
