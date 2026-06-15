"""
Compute Earth Mover's Distance (EMD) from InfoGain scales text files.

For each scales file, computes:
  1. Per-channel EMD between the dyadic ladder and interior quantile cutoffs.
  2. Pairwise EMD between channels' interior quantile cutoffs (all i < j).

Reads *_scales.txt files produced by train_scripts/run_infogain_analysis.py
and writes EMD reports to a sibling emd_scores/ directory.

Example:
    cd code
    python train_scripts/compute_scales_emd.py /path/to/algorithm_analysis/scales
"""
import argparse
import ast
import sys
from dataclasses import dataclass
from math import log2
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from scipy.stats import wasserstein_distance

SCALES_HEADER = "scales (one row per channel, comma-separated t cutoffs):"
EMD_VS_DYADIC_HEADER = "emd_vs_dyadic (one score per channel):"
WITHIN_CUSTOM_EMD_HEADER = (
    "within_custom_emd_pairwise "
    "(EMD between interior quantile cutoffs, all channel pairs i < j):"
)


@dataclass(frozen=True)
class ParsedScales:
    source_path: Path
    dataset: str
    T: int
    quantiles: Tuple[float, ...]
    n_inform_channels: int
    dropped_channel_indices: List[int] | None
    scales_shape: Tuple[int, ...]
    scale_rows: Tuple[Tuple[int, ...], ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute EMD between dyadic scales and per-channel interior "
            "quantile cutoffs from InfoGain scales text files."
        )
    )
    parser.add_argument(
        "scales_dir",
        type=Path,
        help="Directory containing *_scales.txt files from run_infogain_analysis.py",
    )
    parser.add_argument(
        "--pattern",
        default="*_scales.txt",
        type=str,
        help="Glob pattern for scales files (default: *_scales.txt)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute and overwrite existing EMD output files",
    )
    return parser.parse_args()


def validate_power_of_two_T(T: int) -> None:
    if T <= 0 or (T & (T - 1)) != 0:
        raise ValueError(f"T must be a positive power of 2; got {T}")


def dyadic_scale_cutoffs(T: int) -> List[int]:
    """
    Full dyadic ladder for max diffusion step T, matching infogain.py
    process_uninformative_channels strategy 'dyadic'.
    """
    validate_power_of_two_T(T)
    J = int(log2(T))
    return [0] + [2 ** j for j in range(J + 1)]


def parse_scales_file(path: Path) -> ParsedScales:
    text = path.read_text()
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    metadata: dict[str, str] = {}
    scales_start = None
    for i, line in enumerate(lines):
        if line == SCALES_HEADER:
            scales_start = i + 1
            break
        if ": " in line:
            key, value = line.split(": ", 1)
            metadata[key] = value

    if scales_start is None:
        raise ValueError(f"Missing scales header in {path}")

    required_keys = ("dataset", "T", "quantiles", "n_inform_channels", "scales_shape")
    missing = [key for key in required_keys if key not in metadata]
    if missing:
        raise ValueError(f"Missing metadata keys in {path}: {missing}")

    T = int(metadata["T"])
    validate_power_of_two_T(T)

    quantiles = tuple(ast.literal_eval(metadata["quantiles"]))
    scales_shape = tuple(ast.literal_eval(metadata["scales_shape"]))

    dropped_raw = metadata.get("dropped_channel_indices", "None")
    dropped_channel_indices = (
        None if dropped_raw == "None" else ast.literal_eval(dropped_raw)
    )

    scale_rows: List[Tuple[int, ...]] = []
    for line in lines[scales_start:]:
        row = tuple(int(v.strip()) for v in line.split(","))
        scale_rows.append(row)

    if len(scale_rows) == 0:
        raise ValueError(f"No scale rows found in {path}")

    return ParsedScales(
        source_path=path,
        dataset=metadata["dataset"],
        T=T,
        quantiles=quantiles,
        n_inform_channels=int(metadata["n_inform_channels"]),
        dropped_channel_indices=dropped_channel_indices,
        scales_shape=scales_shape,
        scale_rows=tuple(scale_rows),
    )


def interior_cutoffs(
    row: Sequence[int],
    T: int,
    source_path: Path,
    channel_index: int,
) -> List[int]:
    if len(row) < 5:
        raise ValueError(
            f"Row {channel_index} in {source_path} has length {len(row)}; "
            "need at least 5 values (0, 1, 2, one quantile cutoff, T)"
        )

    prefix = list(row[:3])
    if prefix != [0, 1, 2]:
        print(
            f"Warning: row {channel_index} in {source_path} "
            f"expected prefix [0, 1, 2], got {prefix}; stripping by position"
        )
    if row[-1] != T:
        print(
            f"Warning: row {channel_index} in {source_path} "
            f"expected trailing T={T}, got {row[-1]}; stripping by position"
        )

    interior = list(row[3:-1])
    if len(interior) == 0:
        raise ValueError(
            f"Row {channel_index} in {source_path} has no interior quantile cutoffs"
        )
    return interior


def emd_uniform_discrete(
    support_a: Sequence[int],
    support_b: Sequence[int],
) -> float:
    """
    1D Earth Mover's Distance between two discrete distributions with
    uniform probability mass 1/n on each support point.
    """
    n_a = len(support_a)
    n_b = len(support_b)
    u_weights = [1.0 / n_a] * n_a
    v_weights = [1.0 / n_b] * n_b
    return float(
        wasserstein_distance(
            support_a,
            support_b,
            u_weights=u_weights,
            v_weights=v_weights,
        )
    )


def emd_output_stem(scales_path: Path) -> str:
    name = scales_path.name
    if name.endswith("_scales.txt"):
        return name[: -len("_scales.txt")]
    return scales_path.stem


def emd_summary_stats(emd_scores: Sequence[float]) -> dict[str, float]:
    scores = np.asarray(emd_scores, dtype=float)
    return {
        "min": float(scores.min()),
        "median": float(np.median(scores)),
        "mean": float(scores.mean()),
        "max": float(scores.max()),
        "std": float(scores.std(ddof=0)),
    }


def save_emd_txt(
    path: Path,
    parsed: ParsedScales,
    emd_vs_dyadic_scores: Sequence[float],
    within_custom_emd_scores: Sequence[float],
) -> None:
    stats = emd_summary_stats(emd_vs_dyadic_scores)
    lines = [
        f"source_scales_file: {parsed.source_path.name}",
        f"dataset: {parsed.dataset}",
        f"T: {parsed.T}",
        f"emd_min: {stats['min']:.6f}",
        f"emd_median: {stats['median']:.6f}",
        f"emd_mean: {stats['mean']:.6f}",
        f"emd_max: {stats['max']:.6f}",
        f"emd_std: {stats['std']:.6f}",
        "channel_cutoffs_used: interior_quantile_only",
        EMD_VS_DYADIC_HEADER,
    ]
    lines.extend(f"{score:.6f}" for score in emd_vs_dyadic_scores)
    lines.append(WITHIN_CUSTOM_EMD_HEADER)
    lines.extend(f"{score:.6f}" for score in within_custom_emd_scores)
    path.write_text("\n".join(lines) + "\n")


def interior_cutoffs_by_channel(parsed: ParsedScales) -> List[List[int]]:
    interiors: List[List[int]] = []
    for channel_index, row in enumerate(parsed.scale_rows):
        interiors.append(
            interior_cutoffs(
                row=row,
                T=parsed.T,
                source_path=parsed.source_path,
                channel_index=channel_index,
            )
        )
    return interiors


def compute_emd_vs_dyadic_scores(
    parsed: ParsedScales,
    interiors: Sequence[Sequence[int]],
) -> List[float]:
    dyadic = dyadic_scale_cutoffs(parsed.T)
    return [emd_uniform_discrete(dyadic, interior) for interior in interiors]


def compute_pairwise_custom_emd_scores(
    interiors: Sequence[Sequence[int]],
) -> List[float]:
    scores: List[float] = []
    n_channels = len(interiors)
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            scores.append(emd_uniform_discrete(interiors[i], interiors[j]))
    return scores


def compute_emd_scores(
    parsed: ParsedScales,
) -> Tuple[List[float], List[float]]:
    interiors = interior_cutoffs_by_channel(parsed)
    emd_vs_dyadic_scores = compute_emd_vs_dyadic_scores(parsed, interiors)
    within_custom_emd_scores = compute_pairwise_custom_emd_scores(interiors)
    return emd_vs_dyadic_scores, within_custom_emd_scores


def process_scales_file(
    scales_path: Path,
    output_dir: Path,
    force: bool,
) -> str:
    output_path = output_dir / f"{emd_output_stem(scales_path)}_emd.txt"
    if output_path.exists() and not force:
        return "skipped"

    parsed = parse_scales_file(scales_path)
    emd_vs_dyadic_scores, within_custom_emd_scores = compute_emd_scores(parsed)
    save_emd_txt(
        output_path,
        parsed,
        emd_vs_dyadic_scores,
        within_custom_emd_scores,
    )
    return "written"


def main() -> None:
    cli = parse_args()
    scales_dir = cli.scales_dir.resolve()

    if not scales_dir.is_dir():
        print(f"Error: scales directory does not exist: {scales_dir}", file=sys.stderr)
        sys.exit(1)

    scales_files = sorted(scales_dir.glob(cli.pattern))
    if len(scales_files) == 0:
        print(
            f"Error: no files matching '{cli.pattern}' in {scales_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir = scales_dir.parent / "emd_scores"
    output_dir.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_skipped = 0
    n_failed = 0

    for scales_path in scales_files:
        try:
            status = process_scales_file(scales_path, output_dir, cli.force)
        except (ValueError, SyntaxError) as exc:
            print(f"Error processing {scales_path.name}: {exc}", file=sys.stderr)
            n_failed += 1
            continue

        if status == "skipped":
            print(f"Skipped (exists): {scales_path.name}")
            n_skipped += 1
        else:
            out_name = f"{emd_output_stem(scales_path)}_emd.txt"
            print(f"Wrote: {out_name}")
            n_written += 1

    print(
        f"Done: {n_written} written, {n_skipped} skipped, "
        f"{n_failed} failed -> {output_dir}"
    )
    if n_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
