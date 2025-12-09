"""Training curves visualization script.

This script:
1. Extracts training metrics from TensorBoard logs
2. Loads best epoch information from checkpoints
3. Generates training curve visualizations:
   - Training/validation loss curves
   - Training/validation accuracy curves
   - Validation F1 score curves
   - Combined 2x2 grid plot
4. Saves all plots to results/training_curves/

Expected runtime: ~1-2 minutes
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

from config.paths import EXPERIMENT_ROOT, RESULTS_ROOT
from config.experiment_config import EXPERIMENTS
from src.visualization import (
    save_figure, set_plot_style,
    get_method_palette, METHOD_COLORS
)


def extract_tensorboard_scalars(log_dir: Path, tags: list) -> pd.DataFrame:
    """Extract scalar values from TensorBoard logs.

    Args:
        log_dir: Directory containing TensorBoard event files
        tags: List of scalar tags to extract

    Returns:
        DataFrame with columns: ['step', 'tag1', 'tag2', ...]
    """
    # Find event files
    event_files = list(log_dir.glob('events.out.tfevents.*'))

    if not event_files:
        print(f"  [WARNING] No TensorBoard logs found in {log_dir}")
        return None

    # Use most recent event file
    event_file = max(event_files, key=lambda p: p.stat().st_mtime)

    # Load event accumulator
    ea = event_accumulator.EventAccumulator(
        str(event_file),
        size_guidance={
            event_accumulator.SCALARS: 0,  # Load all scalars
        }
    )
    ea.Reload()

    # Extract data
    data = {'step': []}
    available_tags = ea.Tags()['scalars']

    for tag in tags:
        if tag in available_tags:
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]

            if not data['step']:
                data['step'] = steps

            data[tag] = values
        else:
            print(f"  [WARNING] Tag '{tag}' not found in logs")

    if data['step']:
        df = pd.DataFrame(data)

        # Rename columns to match expected names in the rest of the script
        rename_map = {
            'Loss/train': 'train_loss',
            'Accuracy/train': 'train_accuracy',
            'Accuracy/val': 'val_accuracy',
            'F1/val': 'val_macro_f1',
            'Kappa/val': 'val_cohen_kappa',
            'LearningRate': 'learning_rate'
        }
        df = df.rename(columns=rename_map)

        return df
    else:
        return None


def load_checkpoint_info(checkpoint_path: Path) -> dict:
    """Load training information from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file

    Returns:
        Dictionary with checkpoint information
    """
    if not checkpoint_path.exists():
        return None

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        return {
            'epoch': checkpoint.get('epoch', None),
            'best_val_metric': checkpoint.get('best_val_metric', None),
            'train_loss': checkpoint.get('train_loss', None),
            'val_loss': checkpoint.get('val_loss', None),
        }
    except Exception as e:
        print(f"  [WARNING] Error loading checkpoint: {e}")
        return None


def plot_single_metric(
    metrics_dict: dict,
    metric_name: str,
    ylabel: str,
    save_path: Path,
    show_best: bool = True
):
    """Plot single metric across all methods.

    Args:
        metrics_dict: Dict of {method: DataFrame with 'epoch' and metric columns}
        metric_name: Name of metric to plot
        ylabel: Y-axis label
        save_path: Where to save the plot
        show_best: Whether to mark best validation epoch
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    methods = list(metrics_dict.keys())
    colors = get_method_palette(methods)

    for (method, df), color in zip(metrics_dict.items(), colors):
        if df is None or metric_name not in df.columns:
            continue

        # Plot metric
        ax.plot(df['epoch'], df[metric_name], '-',
               color=color, linewidth=2.5, label=method, marker='o',
               markersize=4, alpha=0.9)

        # Mark best epoch if it's a validation metric
        if show_best and 'val' in metric_name.lower():
            if metric_name.lower().endswith('loss'):
                best_idx = df[metric_name].idxmin()  # Lower is better for loss
            else:
                best_idx = df[metric_name].idxmax()  # Higher is better for metrics

            best_epoch = df.loc[best_idx, 'epoch']
            best_value = df.loc[best_idx, metric_name]
            ax.plot(best_epoch, best_value, '*', color=color, markersize=15,
                   markeredgewidth=2, markeredgecolor='black', zorder=10)

    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=13, fontweight='bold')
    ax.set_title(f'{ylabel} over Training', fontsize=15, fontweight='bold')
    ax.legend(loc='best', fontsize=11, framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.tick_params(labelsize=11)

    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_combined_curves(
    metrics_dict: dict,
    save_path: Path
):
    """Create 2x2 grid of training curves.

    Args:
        metrics_dict: Dict of {method: DataFrame with training metrics}
        save_path: Where to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    methods = list(metrics_dict.keys())
    colors = get_method_palette(methods)

    # Define plots
    plots = [
        {'col': 'train_loss', 'title': 'Training Loss', 'ylabel': 'Loss', 'best': False},
        {'col': 'val_loss', 'title': 'Validation Loss', 'ylabel': 'Loss', 'best': True},
        {'col': 'val_accuracy', 'title': 'Validation Accuracy', 'ylabel': 'Accuracy', 'best': True},
        {'col': 'val_macro_f1', 'title': 'Validation Macro F1', 'ylabel': 'F1 Score', 'best': True},
    ]

    for ax, plot_config in zip(axes, plots):
        col = plot_config['col']

        for (method, df), color in zip(metrics_dict.items(), colors):
            if df is None or col not in df.columns:
                continue

            # Plot curve
            ax.plot(df['epoch'], df[col], '-',
                   color=color, linewidth=2.5, label=method,
                   marker='o', markersize=4, alpha=0.9)

            # Mark best epoch
            if plot_config['best']:
                if 'loss' in col:
                    best_idx = df[col].idxmin()
                else:
                    best_idx = df[col].idxmax()

                best_epoch = df.loc[best_idx, 'epoch']
                best_value = df.loc[best_idx, col]
                ax.plot(best_epoch, best_value, '*', color=color, markersize=15,
                       markeredgewidth=2, markeredgecolor='black', zorder=10)

        ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
        ax.set_ylabel(plot_config['ylabel'], fontsize=12, fontweight='bold')
        ax.set_title(plot_config['title'], fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(alpha=0.3, linestyle='--')

    fig.suptitle('Training Curves - All Methods', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def create_training_summary_table(
    metrics_dict: dict,
    checkpoints_dict: dict,
    save_path: Path
):
    """Create summary table of training results.

    Args:
        metrics_dict: Dict of {method: DataFrame with training metrics}
        checkpoints_dict: Dict of {method: checkpoint info}
        save_path: Where to save the table
    """
    summary_data = []

    for method in metrics_dict.keys():
        df = metrics_dict[method]
        ckpt = checkpoints_dict.get(method, {})

        if df is None:
            continue

        # Get final and best metrics
        final_epoch = df['epoch'].max() if 'epoch' in df.columns else None

        data = {
            'Method': method,
            'Final_Epoch': final_epoch,
            'Best_Epoch': ckpt.get('epoch', None),
            'Best_Val_F1': ckpt.get('best_val_metric', None),
        }

        # Add final values
        if 'train_loss' in df.columns:
            data['Final_Train_Loss'] = df['train_loss'].iloc[-1]
        if 'val_loss' in df.columns:
            data['Final_Val_Loss'] = df['val_loss'].iloc[-1]
        if 'val_accuracy' in df.columns:
            data['Final_Val_Accuracy'] = df['val_accuracy'].iloc[-1]
        if 'val_macro_f1' in df.columns:
            data['Final_Val_F1'] = df['val_macro_f1'].iloc[-1]

        summary_data.append(data)

    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(save_path, index=False)

    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(df_summary.to_string(index=False))
    print("=" * 80)

    return df_summary


def main():
    """Main function for training curves visualization."""
    print("\n" + "=" * 80)
    print("TRAINING CURVES VISUALIZATION")
    print("=" * 80)

    # Set plotting style
    set_plot_style('whitegrid', 'paper', font_scale=1.2)

    # Create output directory
    output_dir = RESULTS_ROOT / 'training_curves'
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Methods to process
    methods = ['baseline', 'macenko', 'reinhard', 'vahadane']

    # Tags to extract from TensorBoard (actual tag names from the logs)
    tags = [
        'Loss/train',
        'Accuracy/train',
        'Accuracy/val',
        'F1/val',
        'Kappa/val',
        'LearningRate'
    ]

    print("\n" + "-" * 80)
    print("Extracting training metrics from TensorBoard logs...")
    print("-" * 80)

    metrics_dict = {}
    checkpoints_dict = {}

    for method in methods:
        print(f"\nProcessing {method}...")

        # Get paths
        exp_dir = EXPERIMENTS[method]['save_dir']
        logs_dir = exp_dir / 'logs'
        checkpoint_path = exp_dir / 'checkpoints' / 'best.pth'

        # Extract metrics from TensorBoard
        df = extract_tensorboard_scalars(logs_dir, tags)

        if df is not None:
            # Add epoch column if not present (use step as epoch)
            if 'epoch' not in df.columns and 'step' in df.columns:
                # Assuming step == epoch for most cases
                # Adjust if your logging uses different step counts
                df['epoch'] = df['step']

            metrics_dict[method] = df
            print(f"  Loaded {len(df)} epochs of data")
        else:
            metrics_dict[method] = None
            print(f"  No training data found")

        # Load checkpoint info
        ckpt_info = load_checkpoint_info(checkpoint_path)
        if ckpt_info:
            checkpoints_dict[method] = ckpt_info
            print(f"  Best epoch: {ckpt_info['epoch']}, Best Val F1: {ckpt_info['best_val_metric']:.4f}")

    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    # Filter out methods with no data
    valid_metrics = {k: v for k, v in metrics_dict.items() if v is not None}

    if not valid_metrics:
        print("\n[ERROR] No training curves data found. Ensure TensorBoard logs exist.")
        print("Training curves cannot be generated without TensorBoard event files.")
        return 1

    # 1. Training loss curves
    print("\nGenerating training loss plot...")
    loss_metrics = {}
    for method, df in valid_metrics.items():
        if 'train_loss' in df.columns:
            loss_metrics[method] = df[['epoch', 'train_loss']].rename(columns={'train_loss': 'Loss'})

    if loss_metrics:
        plot_single_metric(
            {k: v for k, v in valid_metrics.items() if 'train_loss' in v.columns},
            'train_loss',
            'Training Loss',
            output_dir / 'training_loss.png',
            show_best=False
        )

    # 2. Validation loss curves
    print("Generating validation loss plot...")
    if any('val_loss' in df.columns for df in valid_metrics.values()):
        plot_single_metric(
            valid_metrics,
            'val_loss',
            'Validation Loss',
            output_dir / 'validation_loss.png',
            show_best=True
        )

    # 3. Validation accuracy curves
    print("Generating validation accuracy plot...")
    if any('val_accuracy' in df.columns for df in valid_metrics.values()):
        plot_single_metric(
            valid_metrics,
            'val_accuracy',
            'Validation Accuracy',
            output_dir / 'validation_accuracy.png',
            show_best=True
        )

    # 4. Validation F1 curves
    print("Generating validation F1 plot...")
    if any('val_macro_f1' in df.columns for df in valid_metrics.values()):
        plot_single_metric(
            valid_metrics,
            'val_macro_f1',
            'Validation Macro F1',
            output_dir / 'validation_f1.png',
            show_best=True
        )

    # 5. Combined 2x2 plot
    print("Generating combined training curves plot...")
    plot_combined_curves(
        valid_metrics,
        output_dir / 'all_metrics_combined.png'
    )

    # 6. Summary table
    print("\nGenerating training summary table...")
    summary_df = create_training_summary_table(
        metrics_dict,
        checkpoints_dict,
        output_dir / 'training_summary.csv'
    )

    # Summary
    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"All plots saved to: {output_dir}")
    print("\nGenerated files:")
    print("  - training_loss.png")
    print("  - validation_loss.png")
    print("  - validation_accuracy.png")
    print("  - validation_f1.png")
    print("  - all_metrics_combined.png")
    print("  - training_summary.csv")

    return 0


if __name__ == '__main__':
    sys.exit(main())
