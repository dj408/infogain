"""
Collect per-model EMD summary statistics from emd_scores/ text files
into a pandas DataFrame.

Example:
    cd code
    python train_scripts/collect_emd_stats.py /path/to/algorithm_analysis/emd_scores
    python train_scripts/collect_emd_stats.py /path/to/emd_scores -o emd_summary.csv
"""
import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EMD_VS_DYADIC_HEADER = "emd_vs_dyadic (one score per channel):"
WITHIN_CUSTOM_EMD_HEADER = (
    "within_custom_emd_pairwise "
    "(EMD between interior quantile cutoffs, all channel pairs i < j):"
)
STAT_COLUMNS = ("emd_min", "emd_median", "emd_mean", "emd_max", "emd_std")
WITHIN_CUSTOM_STAT_COLUMNS = (
    "within_custom_emd_mean",
    "within_custom_emd_median",
)
OUTPUT_COLUMNS = (
    "dataset",
    "T",
    "n_channels",
    "emd_min",
    "emd_median",
    "emd_max",
    "emd_mean",
    "emd_std",
    *WITHIN_CUSTOM_STAT_COLUMNS,
)
DATASET_ORDER = (
    "dd",
    "ptc-mr",
    "nci1",
    "mutag",
    "proteins",
    "peptides-func",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect EMD summary statistics from emd_scores text files."
    )
    parser.add_argument(
        "emd_dir",
        type=Path,
        help="Directory containing *_emd.txt files from compute_scales_emd.py",
    )
    parser.add_argument(
        "--pattern",
        default="*_emd.txt",
        type=str,
        help="Glob pattern for EMD report files (default: *_emd.txt)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the summary DataFrame as CSV",
    )
    return parser.parse_args()


SCORE_SECTION_HEADERS = (EMD_VS_DYADIC_HEADER, WITHIN_CUSTOM_EMD_HEADER)


def parse_score_section(
    lines: list[str],
    header: str,
) -> tuple[int, list[float]]:
    try:
        header_index = lines.index(header)
    except ValueError as exc:
        raise ValueError(f"Missing header '{header}' in file") from exc

    scores: list[float] = []
    for line in lines[header_index + 1:]:
        if line in SCORE_SECTION_HEADERS:
            break
        scores.append(float(line))
    return header_index, scores


def within_custom_summary_stats(
    within_custom_scores: list[float],
) -> dict[str, float]:
    if len(within_custom_scores) == 0:
        return {
            "within_custom_emd_mean": float("nan"),
            "within_custom_emd_median": float("nan"),
        }

    scores = np.asarray(within_custom_scores, dtype=float)
    return {
        "within_custom_emd_mean": float(scores.mean()),
        "within_custom_emd_median": float(np.median(scores)),
    }


def parse_emd_file(path: Path) -> dict[str, Any]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]

    metadata: dict[str, str] = {}
    score_headers = {EMD_VS_DYADIC_HEADER, WITHIN_CUSTOM_EMD_HEADER}
    for line in lines:
        if line in score_headers:
            continue
        if ": " in line:
            key, value = line.split(": ", 1)
            metadata[key] = value

    required_keys = ("dataset", "T", *STAT_COLUMNS)
    missing = [key for key in required_keys if key not in metadata]
    if missing:
        raise ValueError(f"Missing metadata keys in {path}: {missing}")

    _, per_channel_scores = parse_score_section(lines, EMD_VS_DYADIC_HEADER)
    if len(per_channel_scores) == 0:
        raise ValueError(f"No per-channel EMD scores found in {path}")

    within_custom_scores: list[float] = []
    if WITHIN_CUSTOM_EMD_HEADER in lines:
        _, within_custom_scores = parse_score_section(
            lines,
            WITHIN_CUSTOM_EMD_HEADER,
        )

    within_custom_stats = within_custom_summary_stats(within_custom_scores)

    return {
        "dataset": metadata["dataset"],
        "T": int(metadata["T"]),
        "n_channels": len(per_channel_scores),
        "emd_min": float(metadata["emd_min"]),
        "emd_median": float(metadata["emd_median"]),
        "emd_mean": float(metadata["emd_mean"]),
        "emd_max": float(metadata["emd_max"]),
        "emd_std": float(metadata["emd_std"]),
        **within_custom_stats,
    }


def normalize_dataset_name(name: str) -> str:
    return name.lower().replace("_", "-")


def dataset_sort_key(name: str) -> int:
    normalized = normalize_dataset_name(name)
    try:
        return DATASET_ORDER.index(normalized)
    except ValueError:
        return len(DATASET_ORDER)


def order_emd_stats_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, list(OUTPUT_COLUMNS)]
    return df.sort_values(
        by="dataset",
        key=lambda series: series.map(dataset_sort_key),
    ).reset_index(drop=True)


def collect_emd_stats(emd_dir: Path, pattern: str = "*_emd.txt") -> pd.DataFrame:
    emd_files = sorted(emd_dir.glob(pattern))
    if len(emd_files) == 0:
        raise FileNotFoundError(
            f"No files matching '{pattern}' in {emd_dir}"
        )

    rows: list[dict[str, Any]] = []
    for emd_path in emd_files:
        rows.append(parse_emd_file(emd_path))

    return order_emd_stats_df(pd.DataFrame(rows))


def main() -> None:
    cli = parse_args()
    emd_dir = cli.emd_dir.resolve()

    if not emd_dir.is_dir():
        print(f"Error: EMD directory does not exist: {emd_dir}", file=sys.stderr)
        sys.exit(1)

    try:
        df = collect_emd_stats(emd_dir, cli.pattern)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if cli.output is not None:
        cli.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cli.output, index=False)
        print(f"Wrote {len(df)} rows to {cli.output.resolve()}")
    else:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
