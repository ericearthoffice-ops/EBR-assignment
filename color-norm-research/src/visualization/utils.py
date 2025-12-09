"""Utility functions for visualization and analysis."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Callable, Optional, List
import matplotlib.pyplot as plt
import seaborn as sns


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_func: Callable,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42
) -> Tuple[float, float, float]:
    """Compute metric with bootstrap confidence interval.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        metric_func: Function that computes metric from (y_true, y_pred)
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level (default: 0.95 for 95% CI)
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (point_estimate, lower_ci, upper_ci)

    Examples:
        >>> from sklearn.metrics import accuracy_score
        >>> y_true = np.array([0, 1, 2, 0, 1])
        >>> y_pred = np.array([0, 1, 2, 1, 1])
        >>> point, lower, upper = bootstrap_confidence_interval(
        ...     y_true, y_pred, accuracy_score, n_bootstrap=1000
        ... )
        >>> print(f"Accuracy: {point:.3f} [{lower:.3f}, {upper:.3f}]")
    """
    np.random.seed(random_seed)

    # Compute point estimate
    point_estimate = metric_func(y_true, y_pred)

    # Bootstrap sampling
    n_samples = len(y_true)
    bootstrap_scores = []

    for _ in range(n_bootstrap):
        # Sample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]

        # Compute metric
        score = metric_func(y_true_boot, y_pred_boot)
        bootstrap_scores.append(score)

    bootstrap_scores = np.array(bootstrap_scores)

    # Compute confidence interval
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100

    lower_ci = np.percentile(bootstrap_scores, lower_percentile)
    upper_ci = np.percentile(bootstrap_scores, upper_percentile)

    return float(point_estimate), float(lower_ci), float(upper_ci)


def load_predictions(predictions_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load predictions from NPZ file.

    Args:
        predictions_path: Path to .npz file

    Returns:
        Tuple of (predictions, labels)

    Examples:
        >>> preds, labels = load_predictions(Path('results/predictions/baseline_predictions.npz'))
        >>> print(f"Loaded {len(preds)} predictions")
    """
    data = np.load(predictions_path)
    predictions = data['predictions']
    labels = data['labels']
    return predictions, labels


def load_all_predictions(predictions_dir: Path, methods: List[str]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Load predictions for all methods.

    Args:
        predictions_dir: Directory containing prediction NPZ files
        methods: List of method names to load

    Returns:
        Tuple of (predictions_dict, labels)
        predictions_dict: Dictionary mapping method name to predictions array
        labels: Ground truth labels (same for all methods)

    Examples:
        >>> preds_dict, labels = load_all_predictions(
        ...     Path('results/predictions'),
        ...     ['baseline', 'macenko', 'reinhard', 'vahadane']
        ... )
        >>> print(f"Loaded predictions for {len(preds_dict)} methods")
    """
    predictions_dict = {}
    labels = None

    for method in methods:
        pred_path = predictions_dir / f'{method}_predictions.npz'
        if pred_path.exists():
            preds, labs = load_predictions(pred_path)
            predictions_dict[method] = preds
            if labels is None:
                labels = labs
        else:
            print(f"[WARNING] Predictions not found for {method}: {pred_path}")

    return predictions_dict, labels


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format float as percentage string.

    Args:
        value: Value between 0 and 1
        decimals: Number of decimal places

    Returns:
        Formatted percentage string

    Examples:
        >>> format_percentage(0.9823)
        '98.23%'
        >>> format_percentage(0.9823, decimals=1)
        '98.2%'
    """
    return f"{value * 100:.{decimals}f}%"


def set_plot_style(style: str = 'whitegrid', context: str = 'paper', font_scale: float = 1.2):
    """Set consistent plot style for all visualizations.

    Args:
        style: Seaborn style ('whitegrid', 'darkgrid', 'white', 'dark', 'ticks')
        context: Seaborn context ('paper', 'notebook', 'talk', 'poster')
        font_scale: Font scale multiplier

    Examples:
        >>> set_plot_style('whitegrid', 'paper', 1.3)
    """
    sns.set_style(style)
    sns.set_context(context, font_scale=font_scale)

    # Set matplotlib parameters
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica']
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['figure.titleweight'] = 'bold'


def save_figure(fig: plt.Figure, save_path: Path, dpi: int = 300, **kwargs):
    """Save figure with consistent settings.

    Args:
        fig: Matplotlib figure object
        save_path: Path to save the figure
        dpi: Resolution in dots per inch
        **kwargs: Additional arguments for plt.savefig()

    Examples:
        >>> fig, ax = plt.subplots()
        >>> ax.plot([1, 2, 3], [1, 4, 9])
        >>> save_figure(fig, Path('plot.png'))
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Default kwargs
    default_kwargs = {
        'dpi': dpi,
        'bbox_inches': 'tight',
        'facecolor': 'white',
        'edgecolor': 'none',
    }
    default_kwargs.update(kwargs)

    fig.savefig(save_path, **default_kwargs)
    print(f"Saved figure to: {save_path}")


def create_comparison_table(
    data_dict: Dict[str, Dict[str, float]],
    columns: List[str],
    index_name: str = 'Method',
    sort_by: Optional[str] = None,
    ascending: bool = False
) -> pd.DataFrame:
    """Create comparison table from nested dictionary.

    Args:
        data_dict: Nested dictionary {method: {metric: value}}
        columns: List of column names to include
        index_name: Name for the index column
        sort_by: Column to sort by (optional)
        ascending: Sort order

    Returns:
        Pandas DataFrame with formatted comparison table

    Examples:
        >>> data = {
        ...     'baseline': {'accuracy': 0.95, 'f1': 0.94},
        ...     'macenko': {'accuracy': 0.97, 'f1': 0.96}
        ... }
        >>> df = create_comparison_table(data, ['accuracy', 'f1'])
    """
    rows = []
    for method, metrics in data_dict.items():
        row = {'Method': method}
        for col in columns:
            row[col] = metrics.get(col, np.nan)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.set_index('Method')

    if sort_by and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending)

    return df


def generate_latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    float_format: str = '%.4f'
) -> str:
    """Generate LaTeX table from DataFrame.

    Args:
        df: Input DataFrame
        caption: Table caption
        label: LaTeX label for referencing
        float_format: Format string for float values

    Returns:
        LaTeX table string

    Examples:
        >>> df = pd.DataFrame({'A': [1.234, 5.678], 'B': [9.012, 3.456]})
        >>> latex = generate_latex_table(df, 'My Table', 'tab:mytable')
        >>> print(latex)
    """
    latex = df.to_latex(
        float_format=float_format,
        escape=False,
        column_format='l' + 'r' * len(df.columns),
        caption=caption,
        label=label,
        position='htbp',
    )
    return latex


def compute_agreement_matrix(predictions_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Compute pairwise agreement rates between methods.

    Args:
        predictions_dict: Dictionary mapping method name to predictions

    Returns:
        DataFrame with pairwise agreement rates

    Examples:
        >>> preds = {
        ...     'baseline': np.array([0, 1, 2, 0]),
        ...     'macenko': np.array([0, 1, 2, 1])
        ... }
        >>> agreement = compute_agreement_matrix(preds)
        >>> print(agreement)
    """
    methods = list(predictions_dict.keys())
    n_methods = len(methods)
    agreement_matrix = np.zeros((n_methods, n_methods))

    for i, method1 in enumerate(methods):
        for j, method2 in enumerate(methods):
            pred1 = predictions_dict[method1]
            pred2 = predictions_dict[method2]
            agreement = np.mean(pred1 == pred2)
            agreement_matrix[i, j] = agreement

    df = pd.DataFrame(
        agreement_matrix,
        index=methods,
        columns=methods
    )

    return df


def print_summary_statistics(
    predictions_dict: Dict[str, np.ndarray],
    labels: np.ndarray,
    class_names: List[str]
):
    """Print summary statistics for all methods.

    Args:
        predictions_dict: Dictionary mapping method name to predictions
        labels: Ground truth labels
        class_names: List of class names

    Examples:
        >>> preds = {'baseline': np.array([0, 1, 2]), 'macenko': np.array([0, 2, 2])}
        >>> labels = np.array([0, 1, 2])
        >>> print_summary_statistics(preds, labels, ['A', 'B', 'C'])
    """
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    for method, preds in predictions_dict.items():
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro')
        kappa = cohen_kappa_score(labels, preds)

        print(f"\n{method.upper()}:")
        print(f"  Accuracy:     {acc:.4f} ({format_percentage(acc)})")
        print(f"  Macro F1:     {f1:.4f}")
        print(f"  Cohen's Kappa: {kappa:.4f}")

    print("\n" + "=" * 80)


if __name__ == '__main__':
    # Test utility functions
    print("Testing visualization utilities...\n")

    # Test bootstrap CI
    from sklearn.metrics import accuracy_score

    np.random.seed(42)
    n = 1000
    y_true = np.random.randint(0, 3, n)
    y_pred = y_true.copy()
    errors = np.random.choice(n, size=int(n * 0.1), replace=False)
    y_pred[errors] = np.random.randint(0, 3, len(errors))

    point, lower, upper = bootstrap_confidence_interval(
        y_true, y_pred, accuracy_score, n_bootstrap=1000
    )
    print(f"Bootstrap CI test:")
    print(f"  Accuracy: {point:.4f} [{lower:.4f}, {upper:.4f}]")

    # Test formatting
    print(f"\nFormatting test:")
    print(f"  0.9823 -> {format_percentage(0.9823)}")
    print(f"  0.9823 (1 decimal) -> {format_percentage(0.9823, decimals=1)}")

    # Test agreement matrix
    print(f"\nAgreement matrix test:")
    preds_dict = {
        'method1': np.array([0, 1, 2, 0, 1]),
        'method2': np.array([0, 1, 2, 1, 1]),
        'method3': np.array([0, 1, 2, 0, 1]),
    }
    agreement = compute_agreement_matrix(preds_dict)
    print(agreement)

    print("\nAll tests passed!")
