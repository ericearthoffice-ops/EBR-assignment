"""Performance comparison visualization script.

This script:
1. Loads prediction results from all methods
2. Computes per-class metrics with bootstrap confidence intervals
3. Generates comprehensive comparison visualizations:
   - Bar charts with 95% CI
   - Per-class heatmaps
   - Radar charts
   - Effect size comparison
   - McNemar p-value matrix
4. Saves all plots to results/performance/

Expected runtime: ~5-10 minutes (bootstrap takes time)
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, precision_score, recall_score
from tqdm import tqdm

from config.paths import RESULTS_ROOT, CLASS_NAMES
from src.visualization import (
    plot_bar_comparison, plot_heatmap, plot_radar_chart,
    plot_pvalue_matrix, save_figure, set_plot_style,
    bootstrap_confidence_interval, load_all_predictions,
    format_percentage
)


def compute_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute per-class F1, precision, recall.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels

    Returns:
        Dictionary with per-class metrics
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)

    return {
        'f1': f1_per_class,
        'precision': precision_per_class,
        'recall': recall_per_class
    }


def plot_overall_comparison_with_ci(
    predictions_dict: dict,
    labels: np.ndarray,
    save_dir: Path,
    n_bootstrap: int = 1000
):
    """Plot overall performance comparison with confidence intervals.

    Args:
        predictions_dict: Dictionary mapping method to predictions
        labels: Ground truth labels
        save_dir: Directory to save plots
        n_bootstrap: Number of bootstrap samples for CI
    """
    print("\n" + "=" * 80)
    print("Computing bootstrap confidence intervals...")
    print("=" * 80)

    methods = list(predictions_dict.keys())
    metrics_data = {
        'Method': [],
        'Accuracy': [], 'Accuracy_Lower': [], 'Accuracy_Upper': [],
        'Macro_F1': [], 'F1_Lower': [], 'F1_Upper': [],
        'Cohen_Kappa': [], 'Kappa_Lower': [], 'Kappa_Upper': []
    }

    for method in tqdm(methods, desc="Bootstrap CI"):
        preds = predictions_dict[method]

        # Compute metrics with bootstrap CI
        acc, acc_lower, acc_upper = bootstrap_confidence_interval(
            labels, preds, accuracy_score, n_bootstrap=n_bootstrap
        )
        f1, f1_lower, f1_upper = bootstrap_confidence_interval(
            labels, preds, lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro'),
            n_bootstrap=n_bootstrap
        )
        kappa, kappa_lower, kappa_upper = bootstrap_confidence_interval(
            labels, preds, cohen_kappa_score, n_bootstrap=n_bootstrap
        )

        metrics_data['Method'].append(method)
        metrics_data['Accuracy'].append(acc)
        metrics_data['Accuracy_Lower'].append(acc_lower)
        metrics_data['Accuracy_Upper'].append(acc_upper)
        metrics_data['Macro_F1'].append(f1)
        metrics_data['F1_Lower'].append(f1_lower)
        metrics_data['F1_Upper'].append(f1_upper)
        metrics_data['Cohen_Kappa'].append(kappa)
        metrics_data['Kappa_Lower'].append(kappa_lower)
        metrics_data['Kappa_Upper'].append(kappa_upper)

    df = pd.DataFrame(metrics_data)

    # Plot with error bars
    print("\nGenerating bar chart with confidence intervals...")

    # Prepare error bar data
    error_bars = {}
    for _, row in df.iterrows():
        method = row['Method']
        error_bars[method] = {
            'Accuracy': (row['Accuracy_Lower'], row['Accuracy_Upper']),
            'Macro_F1': (row['F1_Lower'], row['F1_Upper']),
            'Cohen_Kappa': (row['Kappa_Lower'], row['Kappa_Upper'])
        }

    # Create DataFrame for plotting
    plot_df = df.set_index('Method')[['Accuracy', 'Macro_F1', 'Cohen_Kappa']]

    # Plot
    save_path = save_dir / 'overall_comparison_with_ci.png'
    plot_bar_comparison(
        plot_df,
        ['Accuracy', 'Macro_F1', 'Cohen_Kappa'],
        save_path,
        title="Overall Performance Comparison (with 95% CI)",
        ylabel="Score",
        figsize=(14, 6),
        show_values=False,  # Too cluttered with error bars
        error_bars=error_bars
    )

    # Save detailed table
    df_display = df.copy()

    # Create CI columns with correct column names
    df_display['Accuracy_CI'] = df_display.apply(
        lambda row: f"[{row['Accuracy_Lower']:.4f}, {row['Accuracy_Upper']:.4f}]",
        axis=1
    )
    df_display['F1_CI'] = df_display.apply(
        lambda row: f"[{row['F1_Lower']:.4f}, {row['F1_Upper']:.4f}]",
        axis=1
    )
    df_display['Kappa_CI'] = df_display.apply(
        lambda row: f"[{row['Kappa_Lower']:.4f}, {row['Kappa_Upper']:.4f}]",
        axis=1
    )

    summary_df = df_display[['Method', 'Accuracy', 'Accuracy_CI', 'Macro_F1', 'F1_CI', 'Cohen_Kappa', 'Kappa_CI']]
    summary_path = save_dir / 'performance_with_ci.csv'
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved detailed metrics to: {summary_path}")

    return df


def plot_per_class_heatmap_comparison(
    predictions_dict: dict,
    labels: np.ndarray,
    save_dir: Path
):
    """Plot heatmap of per-class F1 scores.

    Args:
        predictions_dict: Dictionary mapping method to predictions
        labels: Ground truth labels
        save_dir: Directory to save plots
    """
    print("\nGenerating per-class F1 heatmap...")

    methods = list(predictions_dict.keys())
    n_classes = len(CLASS_NAMES)

    # Compute per-class F1 for all methods
    f1_matrix = np.zeros((n_classes, len(methods)))

    for j, method in enumerate(methods):
        preds = predictions_dict[method]
        metrics = compute_per_class_metrics(labels, preds)
        f1_matrix[:, j] = metrics['f1']

    # Plot heatmap
    save_path = save_dir / 'per_class_heatmap.png'
    plot_heatmap(
        f1_matrix,
        row_labels=CLASS_NAMES,
        col_labels=methods,
        save_path=save_path,
        title="Per-Class F1 Scores",
        xlabel="Method",
        ylabel="Tissue Class",
        cmap='YlGnBu',
        vmin=0.0,
        vmax=1.0,
        annot=True,
        fmt='.3f',
        figsize=(10, 10),
        cbar_label="F1 Score"
    )

    # Save as CSV
    df = pd.DataFrame(f1_matrix, index=CLASS_NAMES, columns=methods)
    csv_path = save_dir / 'per_class_f1_scores.csv'
    df.to_csv(csv_path)
    print(f"Saved per-class F1 scores to: {csv_path}")


def plot_radar_charts_all_methods(
    predictions_dict: dict,
    labels: np.ndarray,
    save_dir: Path
):
    """Plot radar chart showing per-class performance for all methods.

    Args:
        predictions_dict: Dictionary mapping method to predictions
        labels: Ground truth labels
        save_dir: Directory to save plots
    """
    print("\nGenerating radar charts...")

    methods = list(predictions_dict.keys())

    # Compute per-class F1 for all methods
    radar_data = {}
    for method in methods:
        preds = predictions_dict[method]
        metrics = compute_per_class_metrics(labels, preds)
        radar_data[method] = metrics['f1']

    # Plot radar chart
    save_path = save_dir / 'radar_chart_all_methods.png'
    plot_radar_chart(
        radar_data,
        categories=CLASS_NAMES,
        save_path=save_path,
        title="Per-Class F1 Scores - Radar Chart",
        figsize=(12, 12),
        ylim=(0, 1)
    )


def plot_effect_size_comparison(
    summary_df: pd.DataFrame,
    save_dir: Path
):
    """Plot effect size (accuracy improvement over baseline).

    Args:
        summary_df: Summary dataframe from statistical analysis
        save_dir: Directory to save plots
    """
    print("\nGenerating effect size comparison...")

    # Ensure 'baseline' is in the data
    if 'baseline' not in summary_df['Method'].values:
        print("[WARNING] Baseline not found, skipping effect size plot")
        return

    baseline_acc = summary_df[summary_df['Method'] == 'baseline']['Accuracy'].iloc[0]

    # Compute improvements
    improvements = []
    methods_filtered = []
    for _, row in summary_df.iterrows():
        if row['Method'] != 'baseline':
            improvement = row['Accuracy'] - baseline_acc
            improvements.append(improvement)
            methods_filtered.append(row['Method'])

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    from src.visualization.colors import get_method_palette
    colors = get_method_palette(methods_filtered)

    bars = ax.bar(methods_filtered, improvements, color=colors,
                   edgecolor='black', linewidth=2, alpha=0.8)

    # Add value labels
    for bar, val in zip(bars, improvements):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height,
               f'{val:+.3f}\n({format_percentage(val, decimals=1)})',
               ha='center', va='bottom' if val > 0 else 'top',
               fontsize=11, fontweight='bold')

    # Reference line at +5% (hypothesis threshold)
    ax.axhline(y=0.05, color='red', linestyle='--', linewidth=2,
              label='Hypothesis Threshold (+5%)', alpha=0.7)

    ax.set_xlabel('Method', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy Improvement over Baseline', fontsize=12, fontweight='bold')
    ax.set_title('Effect Size: Accuracy Improvement', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.tick_params(axis='x', rotation=0)

    save_path = save_dir / 'effect_size_comparison.png'
    save_figure(fig, save_path)
    plt.close()


def plot_mcnemar_pvalue_heatmap(
    mcnemar_df: pd.DataFrame,
    save_dir: Path,
    alpha: float = 0.0083
):
    """Plot heatmap of McNemar test p-values.

    Args:
        mcnemar_df: McNemar results dataframe
        save_dir: Directory to save plots
        alpha: Significance threshold (Bonferroni corrected)
    """
    print("\nGenerating McNemar p-value matrix...")

    # Extract unique methods
    methods = sorted(set(mcnemar_df['Method1'].tolist() + mcnemar_df['Method2'].tolist()))
    n_methods = len(methods)

    # Create p-value matrix
    pvalue_matrix = np.ones((n_methods, n_methods))

    for _, row in mcnemar_df.iterrows():
        i = methods.index(row['Method1'])
        j = methods.index(row['Method2'])
        pvalue_matrix[i, j] = row['P-value']
        pvalue_matrix[j, i] = row['P-value']  # Symmetric

    # Plot
    save_path = save_dir / 'mcnemar_pvalue_matrix.png'
    plot_pvalue_matrix(
        pvalue_matrix,
        method_names=methods,
        save_path=save_path,
        title="McNemar Test P-values (Pairwise Comparisons)",
        alpha=alpha,
        figsize=(10, 10)
    )


def create_performance_summary_table(
    predictions_dict: dict,
    labels: np.ndarray,
    save_dir: Path
):
    """Create comprehensive performance summary table.

    Args:
        predictions_dict: Dictionary mapping method to predictions
        labels: Ground truth labels
        save_dir: Directory to save table
    """
    print("\nCreating comprehensive performance summary...")

    methods = list(predictions_dict.keys())
    summary_data = []

    for method in methods:
        preds = predictions_dict[method]

        # Overall metrics
        acc = accuracy_score(labels, preds)
        macro_f1 = f1_score(labels, preds, average='macro')
        micro_f1 = f1_score(labels, preds, average='micro')
        weighted_f1 = f1_score(labels, preds, average='weighted')
        macro_precision = precision_score(labels, preds, average='macro', zero_division=0)
        macro_recall = recall_score(labels, preds, average='macro', zero_division=0)
        kappa = cohen_kappa_score(labels, preds)

        # Per-class metrics
        per_class = compute_per_class_metrics(labels, preds)

        summary_data.append({
            'Method': method,
            'Accuracy': acc,
            'Macro_F1': macro_f1,
            'Micro_F1': micro_f1,
            'Weighted_F1': weighted_f1,
            'Macro_Precision': macro_precision,
            'Macro_Recall': macro_recall,
            'Cohen_Kappa': kappa,
            **{f'{cls}_F1': per_class['f1'][i] for i, cls in enumerate(CLASS_NAMES)}
        })

    df = pd.DataFrame(summary_data)
    df = df.sort_values('Macro_F1', ascending=False)

    # Save
    save_path = save_dir / 'comprehensive_performance_summary.csv'
    df.to_csv(save_path, index=False)
    print(f"Saved comprehensive summary to: {save_path}")

    # Print top-level summary
    print("\n" + "=" * 80)
    print("PERFORMANCE SUMMARY")
    print("=" * 80)
    print(df[['Method', 'Accuracy', 'Macro_F1', 'Cohen_Kappa']].to_string(index=False))
    print("=" * 80)

    return df


def main():
    """Main function for performance comparison visualization."""
    print("\n" + "=" * 80)
    print("PERFORMANCE COMPARISON VISUALIZATION")
    print("=" * 80)

    # Set plotting style
    set_plot_style('whitegrid', 'paper', font_scale=1.2)

    # Create output directory
    output_dir = RESULTS_ROOT / 'performance'
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Load predictions
    predictions_dir = RESULTS_ROOT / 'predictions'
    methods = ['baseline', 'macenko', 'reinhard', 'vahadane']

    print("\n" + "-" * 80)
    print("Loading predictions...")
    predictions_dict, labels = load_all_predictions(predictions_dir, methods)

    if len(predictions_dict) == 0:
        print("\n[ERROR] No predictions found. Please run script 06 first.")
        return 1

    print(f"Loaded predictions for: {list(predictions_dict.keys())}")
    print(f"Number of test samples: {len(labels):,}")

    # Load summary data from statistical analysis
    summary_path = RESULTS_ROOT / 'statistical_tests' / 'summary.csv'
    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
    else:
        print(f"[WARNING] Summary file not found: {summary_path}")
        summary_df = None

    # Load McNemar results
    mcnemar_path = RESULTS_ROOT / 'statistical_tests' / 'mcnemar_results.csv'
    if mcnemar_path.exists():
        mcnemar_df = pd.read_csv(mcnemar_path)
    else:
        print(f"[WARNING] McNemar results not found: {mcnemar_path}")
        mcnemar_df = None

    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    # 1. Overall comparison with CI
    ci_df = plot_overall_comparison_with_ci(
        predictions_dict, labels, output_dir, n_bootstrap=1000
    )

    # 2. Per-class heatmap
    plot_per_class_heatmap_comparison(
        predictions_dict, labels, output_dir
    )

    # 3. Radar charts
    plot_radar_charts_all_methods(
        predictions_dict, labels, output_dir
    )

    # 4. Effect size comparison
    if summary_df is not None:
        plot_effect_size_comparison(summary_df, output_dir)

    # 5. McNemar p-value matrix
    if mcnemar_df is not None:
        plot_mcnemar_pvalue_heatmap(mcnemar_df, output_dir)

    # 6. Comprehensive summary table
    performance_df = create_performance_summary_table(
        predictions_dict, labels, output_dir
    )

    # Summary
    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"All plots saved to: {output_dir}")
    print("\nGenerated files:")
    print("  - overall_comparison_with_ci.png")
    print("  - per_class_heatmap.png")
    print("  - radar_chart_all_methods.png")
    print("  - effect_size_comparison.png")
    print("  - mcnemar_pvalue_matrix.png")
    print("  - comprehensive_performance_summary.csv")
    print("  - performance_with_ci.csv")
    print("  - per_class_f1_scores.csv")

    return 0


if __name__ == '__main__':
    sys.exit(main())
