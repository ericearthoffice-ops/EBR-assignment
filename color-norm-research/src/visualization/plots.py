"""Plotting functions for color normalization research."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path as MplPath
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D

from .colors import (
    METHOD_COLORS, CLASS_COLORS, SEQUENTIAL_CMAP,
    DIVERGING_CMAP, get_method_palette, get_class_palette
)
from .utils import save_figure, format_percentage


def plot_bar_comparison(
    data: pd.DataFrame,
    metrics: List[str],
    save_path: Path,
    title: str = "Performance Comparison",
    ylabel: str = "Score",
    figsize: Tuple[int, int] = (12, 5),
    show_values: bool = True,
    error_bars: Optional[Dict[str, Dict[str, Tuple[float, float]]]] = None
):
    """Plot bar chart comparing methods across multiple metrics.

    Args:
        data: DataFrame with 'Method' index and metric columns
        metrics: List of metrics to plot
        save_path: Where to save the plot
        title: Plot title
        ylabel: Y-axis label
        figsize: Figure size (width, height)
        show_values: Whether to show values on bars
        error_bars: Optional dict {method: {metric: (lower_ci, upper_ci)}}

    Examples:
        >>> df = pd.DataFrame({
        ...     'Accuracy': [0.95, 0.97, 0.96, 0.98],
        ...     'F1': [0.94, 0.96, 0.95, 0.97]
        ... }, index=['baseline', 'macenko', 'reinhard', 'vahadane'])
        >>> plot_bar_comparison(df, ['Accuracy', 'F1'], Path('comparison.png'))
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)

    if n_metrics == 1:
        axes = [axes]

    methods = data.index.tolist()
    colors = get_method_palette(methods)

    for ax, metric in zip(axes, metrics):
        values = data[metric].values

        # Calculate error bars if provided
        if error_bars:
            yerr_lower = []
            yerr_upper = []
            for method in methods:
                if method in error_bars and metric in error_bars[method]:
                    lower, upper = error_bars[method][metric]
                    yerr_lower.append(values[methods.index(method)] - lower)
                    yerr_upper.append(upper - values[methods.index(method)])
                else:
                    yerr_lower.append(0)
                    yerr_upper.append(0)
            yerr = [yerr_lower, yerr_upper]
        else:
            yerr = None

        bars = ax.bar(methods, values, color=colors, edgecolor='black', linewidth=1.5,
                       yerr=yerr, capsize=5, error_kw={'linewidth': 2})

        # Add value labels on bars
        if show_values:
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height,
                       f'{value:.4f}',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(metric, fontsize=14, fontweight='bold')
        ax.set_ylim([0, min(1.1, max(values) * 1.15)])
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_heatmap(
    data: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    save_path: Path,
    title: str = "Heatmap",
    xlabel: str = "Columns",
    ylabel: str = "Rows",
    cmap: str = SEQUENTIAL_CMAP,
    vmin: float = 0.0,
    vmax: float = 1.0,
    annot: bool = True,
    fmt: str = '.3f',
    figsize: Tuple[int, int] = (10, 8),
    cbar_label: str = "Value"
):
    """Plot heatmap with annotations.

    Args:
        data: 2D array of values
        row_labels: Labels for rows
        col_labels: Labels for columns
        save_path: Where to save the plot
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        cmap: Colormap name
        vmin: Minimum value for color scale
        vmax: Maximum value for color scale
        annot: Whether to annotate cells with values
        fmt: Format string for annotations
        figsize: Figure size (width, height)
        cbar_label: Colorbar label

    Examples:
        >>> data = np.random.rand(9, 4)
        >>> plot_heatmap(data, ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9'],
        ...              ['M1', 'M2', 'M3', 'M4'], Path('heatmap.png'))
    """
    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')

    # Set ticks
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, fontsize=11)
    ax.set_yticklabels(row_labels, fontsize=11)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add annotations
    if annot:
        for i in range(len(row_labels)):
            for j in range(len(col_labels)):
                text = ax.text(j, i, format(data[i, j], fmt),
                              ha="center", va="center", color="black" if data[i, j] > 0.5 else "white",
                              fontsize=10, fontweight='bold')

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=12, fontweight='bold')

    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_radar_chart(
    data_dict: Dict[str, np.ndarray],
    categories: List[str],
    save_path: Path,
    title: str = "Radar Chart",
    figsize: Tuple[int, int] = (10, 10),
    ylim: Tuple[float, float] = (0, 1)
):
    """Plot radar chart (spider plot) for multiple methods.

    Args:
        data_dict: Dictionary mapping method name to values array
        categories: List of category names (must match data array length)
        save_path: Where to save the plot
        title: Plot title
        figsize: Figure size (width, height)
        ylim: Y-axis limits (min, max)

    Examples:
        >>> data = {
        ...     'baseline': np.array([0.95, 0.92, 0.98, 0.91, 0.94]),
        ...     'macenko': np.array([0.97, 0.94, 0.99, 0.93, 0.96])
        ... }
        >>> categories = ['Metric1', 'Metric2', 'Metric3', 'Metric4', 'Metric5']
        >>> plot_radar_chart(data, categories, Path('radar.png'))
    """
    # Number of variables
    num_vars = len(categories)

    # Compute angle for each axis
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle

    # Initialize plot
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))

    # Plot each method
    methods = list(data_dict.keys())
    colors = get_method_palette(methods)

    for (method, values), color in zip(data_dict.items(), colors):
        values = values.tolist()
        values += values[:1]  # Complete the circle

        ax.plot(angles, values, 'o-', linewidth=2, label=method, color=color)
        ax.fill(angles, values, alpha=0.15, color=color)

    # Fix axis to go in the right order
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Draw axis lines for each angle and label
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)

    # Set y-axis limits
    ax.set_ylim(ylim)

    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

    # Add title
    plt.title(title, fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_confusion_matrix_grid(
    cm_dict: Dict[str, np.ndarray],
    class_names: List[str],
    save_path: Path,
    title: str = "Confusion Matrices",
    normalize: bool = True,
    figsize: Tuple[int, int] = (16, 16),
    cmap: str = 'Blues'
):
    """Plot grid of confusion matrices for multiple methods.

    Args:
        cm_dict: Dictionary mapping method name to confusion matrix
        class_names: List of class names
        save_path: Where to save the plot
        title: Overall title
        normalize: Whether to normalize confusion matrices
        figsize: Figure size (width, height)
        cmap: Colormap name

    Examples:
        >>> cm_baseline = np.random.randint(0, 100, (9, 9))
        >>> cm_macenko = np.random.randint(0, 100, (9, 9))
        >>> cms = {'baseline': cm_baseline, 'macenko': cm_macenko}
        >>> plot_confusion_matrix_grid(cms, ['C1', 'C2', ...], Path('grid.png'))
    """
    n_methods = len(cm_dict)
    n_cols = 2
    n_rows = (n_methods + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_methods > 1 else [axes]

    for ax, (method, cm) in zip(axes, cm_dict.items()):
        # Normalize if requested
        if normalize:
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_norm = np.nan_to_num(cm_norm)  # Replace NaN with 0
            fmt = '.2f'
        else:
            cm_norm = cm
            fmt = 'd'

        # Plot heatmap
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            square=True,
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'},
            ax=ax,
            vmin=0,
            vmax=1 if normalize else None
        )

        ax.set_xlabel('Predicted Label', fontsize=10, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=10, fontweight='bold')
        ax.set_title(f'{method.upper()}', fontsize=12, fontweight='bold')

    # Hide unused subplots
    for i in range(n_methods, len(axes)):
        axes[i].axis('off')

    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_training_curves(
    metrics_dict: Dict[str, pd.DataFrame],
    metric_name: str,
    save_path: Path,
    title: Optional[str] = None,
    ylabel: str = "Value",
    figsize: Tuple[int, int] = (12, 6),
    show_best_epoch: bool = True
):
    """Plot training curves for a single metric across methods.

    Args:
        metrics_dict: Dictionary mapping method name to metrics DataFrame
                     DataFrame should have columns: 'epoch', 'train', 'val'
        metric_name: Name of the metric being plotted
        save_path: Where to save the plot
        title: Plot title (auto-generated if None)
        ylabel: Y-axis label
        figsize: Figure size (width, height)
        show_best_epoch: Whether to mark best validation epoch

    Examples:
        >>> metrics = {
        ...     'baseline': pd.DataFrame({'epoch': [1,2,3], 'train': [0.8,0.9,0.95], 'val': [0.75,0.85,0.90]}),
        ...     'macenko': pd.DataFrame({'epoch': [1,2,3], 'train': [0.82,0.92,0.96], 'val': [0.78,0.88,0.92]})
        ... }
        >>> plot_training_curves(metrics, 'Accuracy', Path('curves.png'))
    """
    fig, ax = plt.subplots(figsize=figsize)

    methods = list(metrics_dict.keys())
    colors = get_method_palette(methods)

    for (method, df), color in zip(metrics_dict.items(), colors):
        # Plot training curve
        ax.plot(df['epoch'], df['train'], '-', color=color,
               linewidth=2, alpha=0.7, label=f'{method} (train)')

        # Plot validation curve
        ax.plot(df['epoch'], df['val'], '--', color=color,
               linewidth=2.5, label=f'{method} (val)')

        # Mark best epoch
        if show_best_epoch and 'val' in df.columns:
            best_idx = df['val'].idxmax()
            best_epoch = df.loc[best_idx, 'epoch']
            best_val = df.loc[best_idx, 'val']
            ax.plot(best_epoch, best_val, 'o', color=color, markersize=10,
                   markeredgewidth=2, markeredgecolor='black', zorder=10)

    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')

    if title is None:
        title = f'{metric_name} - Training Curves'
    ax.set_title(title, fontsize=14, fontweight='bold')

    ax.legend(loc='best', fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_distribution(
    data: np.ndarray,
    save_path: Path,
    title: str = "Distribution",
    xlabel: str = "Value",
    ylabel: str = "Density",
    bins: int = 50,
    kde: bool = True,
    figsize: Tuple[int, int] = (10, 6),
    color: str = '#1f77b4'
):
    """Plot histogram with optional KDE overlay.

    Args:
        data: 1D array of values
        save_path: Where to save the plot
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        bins: Number of histogram bins
        kde: Whether to overlay KDE curve
        figsize: Figure size (width, height)
        color: Bar color

    Examples:
        >>> data = np.random.randn(1000)
        >>> plot_distribution(data, Path('dist.png'), title='Normal Distribution')
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Plot histogram
    ax.hist(data, bins=bins, color=color, alpha=0.6, edgecolor='black',
           density=True, label='Histogram')

    # Plot KDE if requested
    if kde:
        from scipy.stats import gaussian_kde
        density = gaussian_kde(data)
        xs = np.linspace(data.min(), data.max(), 200)
        ax.plot(xs, density(xs), 'r-', linewidth=2, label='KDE')

    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_pvalue_matrix(
    pvalues: np.ndarray,
    method_names: List[str],
    save_path: Path,
    title: str = "P-value Matrix",
    alpha: float = 0.05,
    figsize: Tuple[int, int] = (10, 8)
):
    """Plot p-value matrix with significance highlighting.

    Args:
        pvalues: 2D array of p-values (symmetric matrix)
        method_names: List of method names
        save_path: Where to save the plot
        title: Plot title
        alpha: Significance threshold
        figsize: Figure size (width, height)

    Examples:
        >>> pvals = np.array([[1.0, 0.001, 0.05], [0.001, 1.0, 0.02], [0.05, 0.02, 1.0]])
        >>> plot_pvalue_matrix(pvals, ['M1', 'M2', 'M3'], Path('pvals.png'))
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Create masked array for diagonal
    masked_pvalues = np.ma.masked_where(np.eye(len(method_names), dtype=bool), pvalues)

    # Plot heatmap
    im = ax.imshow(masked_pvalues, cmap='RdYlGn_r', vmin=0, vmax=alpha*2, aspect='auto')

    # Set ticks
    ax.set_xticks(np.arange(len(method_names)))
    ax.set_yticks(np.arange(len(method_names)))
    ax.set_xticklabels(method_names, fontsize=11)
    ax.set_yticklabels(method_names, fontsize=11)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add annotations
    for i in range(len(method_names)):
        for j in range(len(method_names)):
            if i != j:
                pval = pvalues[i, j]
                if pval < alpha:
                    text = ax.text(j, i, f'{pval:.4f}*',
                                  ha="center", va="center", color="black",
                                  fontsize=10, fontweight='bold')
                else:
                    text = ax.text(j, i, f'{pval:.4f}',
                                  ha="center", va="center", color="black",
                                  fontsize=10)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('P-value', fontsize=12, fontweight='bold')
    cbar.ax.axhline(y=alpha, color='black', linewidth=2, linestyle='--')

    ax.set_title(f'{title}\n(* indicates p < {alpha})', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


if __name__ == '__main__':
    # Test plotting functions
    print("Testing plotting functions...\n")

    # Create test data
    methods = ['baseline', 'macenko', 'reinhard', 'vahadane']
    metrics_data = {
        'Accuracy': [0.9555, 0.9852, 0.9834, 0.9850],
        'F1': [0.9520, 0.9830, 0.9812, 0.9828],
        'Kappa': [0.9480, 0.9810, 0.9790, 0.9808]
    }
    df = pd.DataFrame(metrics_data, index=methods)

    print("1. Testing bar comparison plot...")
    plot_bar_comparison(df, ['Accuracy', 'F1', 'Kappa'],
                       Path('test_bar_comparison.png'),
                       title="Method Comparison")

    print("2. Testing heatmap...")
    data = np.random.rand(9, 4) * 0.5 + 0.5  # Random data between 0.5 and 1.0
    class_names = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']
    plot_heatmap(data, class_names, methods,
                Path('test_heatmap.png'),
                title="Per-Class F1 Scores",
                xlabel="Method", ylabel="Tissue Class",
                cbar_label="F1 Score")

    print("3. Testing radar chart...")
    radar_data = {
        'baseline': np.random.rand(9) * 0.2 + 0.8,
        'macenko': np.random.rand(9) * 0.15 + 0.85
    }
    plot_radar_chart(radar_data, class_names,
                    Path('test_radar.png'),
                    title="Per-Class Performance")

    print("\nAll plotting tests completed!")
    print("Generated test plots:")
    print("  - test_bar_comparison.png")
    print("  - test_heatmap.png")
    print("  - test_radar.png")
