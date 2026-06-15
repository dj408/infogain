"""
Run InfoGain scale analysis on a full dataset (no CV holdout).

Loads dataset-specific defaults from infogain_testing/*_args.py, applies CLI
overrides, runs calc_custom_P_wavelet_scales, and saves:
  - scales tensor -> algorithm_analysis/scales/{stem}_scales.txt
  - KLD curve plot -> algorithm_analysis/plots/{stem}.png

Example:
    cd code
    python train_scripts/run_infogain_analysis.py \
        --dataset dd --T 16 --scales_quantile_step 0.125
"""
import argparse
import sys
from math import log2
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from numpy.random import RandomState
from torch_geometric.loader import DataLoader

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dataset_creation as dc
from infogain import calc_custom_P_wavelet_scales

SUPPORTED_DATASETS = (
    'dd',
    'nci1',
    'ptc_mr',
    'mutag',
    'proteins',
    'peptides-func',
)
DEFAULT_BATCH_SIZE = 128


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run InfoGain analysis and save scales + KLD plot.'
    )
    parser.add_argument(
        '-d', '--dataset',
        required=True,
        type=str,
        help=f"Dataset key: one of {', '.join(SUPPORTED_DATASETS)}",
    )
    parser.add_argument(
        '-m', '--machine',
        default='desktop',
        type=str,
        help='Machine key for paths/device (see args_template.py)',
    )
    parser.add_argument(
        '--T',
        default=16,
        type=int,
        help='Max diffusion step T (must be a power of 2; default: 16)',
    )
    parser.add_argument(
        '--exclude_noninform_channels',
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            'If set (default), apply EXCLUDED_FEAT_IDX from the dataset args '
            'file before running InfoGain; use --no-exclude_noninform_channels '
            'to include all original channels'
        ),
    )
    parser.add_argument(
        '--scales_quantile_step',
        default=None,
        type=float,
        help=(
            'If provided, set CUSTOM_P_CMLTV_KLD_QUANTILES to '
            'tuple(np.arange(step, 1.0, step)); otherwise use the args file'
        ),
    )
    parser.add_argument(
        '--include_axis_labels',
        default=False,
        action='store_true',
        help='Include title and axis labels on the InfoGain KLD plot',
    )
    parser.add_argument(
        '-v', '--verbosity',
        default=0,
        type=int,
        help='Verbosity passed to calc_custom_P_wavelet_scales',
    )
    return parser.parse_args()


def load_dataset_args(
    dataset_key: str,
    machine: str,
) -> Any:
    dataset_key = dataset_key.lower()
    if 'nci1' in dataset_key:
        import infogain_testing.nci1s_args as a
    elif 'ptc_mr' in dataset_key:
        import infogain_testing.ptc_args as a
    elif 'proteins' in dataset_key:
        import infogain_testing.proteins_args as a
    elif 'dd' in dataset_key:
        import infogain_testing.dd_args as a
    elif 'mutag' in dataset_key:
        import infogain_testing.mutag_args as a
    elif 'peptides-func' in dataset_key or 'peptides_func' in dataset_key:
        import infogain_testing.peptides_func_args as a
    else:
        raise ValueError(
            f"Unrecognized dataset '{dataset_key}'. "
            f"Supported: {', '.join(SUPPORTED_DATASETS)}"
        )
    return a.Args(MACHINE=machine)


def apply_cli_overrides(
    args: Any,
    cli: argparse.Namespace,
) -> Tuple[int, Tuple[float, ...]]:
    T = cli.T
    if T <= 0 or (T & (T - 1)) != 0:
        raise ValueError(f"--T must be a positive power of 2; got {T}")
    args.J = int(log2(T))

    if not cli.exclude_noninform_channels:
        args.EXCLUDED_FEAT_IDX = None

    if cli.scales_quantile_step is not None:
        quantiles = tuple(np.arange(cli.scales_quantile_step, 1.0, cli.scales_quantile_step))
        if len(quantiles) == 0:
            raise ValueError(
                f"--scales_quantile_step={cli.scales_quantile_step} "
                "produced an empty quantile tuple"
            )
        args.CUSTOM_P_CMLTV_KLD_QUANTILES = quantiles
    else:
        quantiles = tuple(args.CUSTOM_P_CMLTV_KLD_QUANTILES)

    args.set_batch_sizes(train_size=DEFAULT_BATCH_SIZE)
    return T, quantiles


def build_tudataset_full_train_container(
    args: Any,
    verbosity: int,
) -> Dict[str, DataLoader]:
    creator = dc.PyG_Dataset_DataContainer_Creator(
        args=args,
        pyg_data_list_filepath=args.DATA_DIR,
        set_idxs_dict={'train': []},
        verbosity=verbosity,
    )
    creator._load_data_list()
    n_graphs = len(creator.data_list)
    creator.set_idxs_dict = {'train': list(range(n_graphs))}
    if 'graph' not in args.TASK:
        raise NotImplementedError(
            f"Node-level tasks are not supported by this script (task={args.TASK})"
        )
    return creator._get_graph_task_dataloader()


def build_peptides_func_full_train_container(
    args: Any,
) -> Dict[str, DataLoader]:
    dataloaders_dict, _ = dc.get_peptides_func_dataloaders_dict(args)
    all_graphs = []
    for split in ('train', 'valid', 'test'):
        all_graphs.extend(list(dataloaders_dict[split].dataset))
    merged_loader = DataLoader(
        dataset=all_graphs,
        batch_size=args.BATCH_SIZES[0],
        shuffle=False,
        num_workers=args.DATALOADER_N_WORKERS,
        drop_last=False,
    )
    return {'train': merged_loader}


def build_full_train_container(
    args: Any,
    dataset_key: str,
    verbosity: int,
) -> Dict[str, DataLoader]:
    dataset_key = dataset_key.lower()
    if 'peptides-func' in dataset_key or 'peptides_func' in dataset_key:
        return build_peptides_func_full_train_container(args)
    return build_tudataset_full_train_container(args, verbosity)


def get_n_input_channels(
    data_container: Dict[str, DataLoader],
) -> int:
    batch = next(iter(data_container['train']))
    x = batch.x
    if x.ndim == 1:
        return 1
    return x.shape[1]


def get_output_dirs(root: str) -> Tuple[Path, Path]:
    base = Path(root) / 'algorithm_analysis'
    scales_dir = base / 'scales'
    plots_dir = base / 'plots'
    scales_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return scales_dir, plots_dir


def make_filename_stem(
    dataset_key: str,
    T: int,
    n_inform_channels: int,
) -> str:
    dataset_slug = dataset_key.lower().replace('_', '-')
    return f"{dataset_slug}_T{T}_nCh{n_inform_channels}"


def count_informative_channels(
    channels_t_is: torch.Tensor,
    n_input_channels: int,
) -> int:
    if channels_t_is.ndim == 2:
        return channels_t_is.shape[0]
    return n_input_channels


def expand_shared_scales_for_save(
    channels_t_is: torch.Tensor,
    n_channels: int,
) -> torch.Tensor:
    """
    When infogain collapses identical channel scales to a 1-d tensor,
    duplicate the shared row so each informative channel is saved.
    """
    if channels_t_is.ndim == 2:
        return channels_t_is
    if n_channels <= 0:
        raise ValueError(f"n_channels must be positive; got {n_channels}")
    return channels_t_is.unsqueeze(0).expand(n_channels, -1).clone()


def save_scales_txt(
    path: Path,
    dataset_key: str,
    T: int,
    quantiles: Tuple[float, ...],
    channels_t_is: torch.Tensor,
    uninform_chan_is: Optional[torch.Tensor],
    n_inform_channels: int,
) -> None:
    scales_cpu = channels_t_is.detach().cpu()
    lines = [
        f"dataset: {dataset_key}",
        f"T: {T}",
        f"quantiles: {quantiles}",
        f"n_inform_channels: {n_inform_channels}",
    ]
    if uninform_chan_is is not None:
        dropped = [int(i) for i in uninform_chan_is.detach().cpu().tolist()]
        lines.append(f"dropped_channel_indices: {dropped}")
    else:
        lines.append("dropped_channel_indices: None")

    lines.append(f"scales_shape: {tuple(scales_cpu.shape)}")
    lines.append("scales (one row per channel, comma-separated t cutoffs):")

    if scales_cpu.ndim == 1:
        row = ', '.join(str(int(v)) for v in scales_cpu.tolist())
        lines.append(row)
    else:
        for row in scales_cpu.tolist():
            lines.append(', '.join(str(int(v)) for v in row))

    path.write_text('\n'.join(lines) + '\n')


def main() -> None:
    cli = parse_args()
    dataset_key = cli.dataset.lower()

    args = load_dataset_args(dataset_key, cli.machine)
    T, quantiles = apply_cli_overrides(args, cli)

    print(f"Dataset: {dataset_key}")
    print(f"T={T}, J={args.J}")
    print(f"quantiles={quantiles}")
    print(
        f"EXCLUDED_FEAT_IDX="
        f"{args.EXCLUDED_FEAT_IDX if args.EXCLUDED_FEAT_IDX is not None else 'None'}"
    )

    data_container = build_full_train_container(args, dataset_key, cli.verbosity)
    n_input_channels = get_n_input_channels(data_container)
    print(f"Loaded {len(data_container['train'].dataset)} graphs, {n_input_channels} channels")

    scales_dir, plots_dir = get_output_dirs(args.ROOT)

    if args.CUSTOM_P_SUBSAMPLE_PROP is not None:
        data_subsample_random_state = RandomState(seed=args.CUSTOM_P_SUBSAMPLE_SEED)
    else:
        data_subsample_random_state = None

    temp_plot_stem = f"_temp_{dataset_key.lower().replace('_', '-')}_T{T}"

    uninform_chan_is, channels_t_is = calc_custom_P_wavelet_scales(
        data_container,
        task=args.TASK,
        device=args.DEVICE,
        fixed_above_zero_floor=args.CUSTOM_P_ZERO_FLOOR,
        data_subsample_prop=args.CUSTOM_P_SUBSAMPLE_PROP,
        data_subsample_random_state=data_subsample_random_state,
        reweight_klds=args.CUSTOM_P_REWEIGHT_KLDS_FOR_CLASS_IMBALANCE,
        T=T,
        cmltv_kld_quantiles=quantiles,
        auto_process_uninformative_channels=args.CUSTOM_P_AUTOPROCESS_UNINFORM_CHAN,
        uninformative_channel_strategy=args.CUSTOM_P_AUTOPROCESS_UNINFORM_CHAN_STRATEGY,
        savepath_kld_by_channel_plot=str(plots_dir),
        kld_by_channel_plot_name=temp_plot_stem,
        include_axis_labels=cli.include_axis_labels,
        row_normalize=True,
        verbosity=cli.verbosity,
        log_diffusion_info=True,
    )

    n_inform_channels = count_informative_channels(channels_t_is, n_input_channels)
    final_stem = make_filename_stem(dataset_key, T, n_inform_channels)

    scales_path = scales_dir / f"{final_stem}_scales.txt"
    temp_plot_path = plots_dir / f"{temp_plot_stem}.png"
    plot_path = plots_dir / f"{final_stem}.png"

    save_scales_txt(
        path=scales_path,
        dataset_key=dataset_key,
        T=T,
        quantiles=quantiles,
        channels_t_is=expand_shared_scales_for_save(
            channels_t_is,
            n_inform_channels,
        ),
        uninform_chan_is=uninform_chan_is,
        n_inform_channels=n_inform_channels,
    )

    if temp_plot_path.exists():
        temp_plot_path.rename(plot_path)

    print(f"Informative channels: {n_inform_channels}")
    print(f"Scales saved to: {scales_path}")
    print(f"Plot saved to: {plot_path}")


if __name__ == '__main__':
    main()
