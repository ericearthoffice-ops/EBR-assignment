"""Metrics computation for model evaluation."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    cohen_kappa_score,
    classification_report,
)

from config.paths import CLASS_NAMES


def compute_metrics(y_true, y_pred, average='macro'):
    """Compute comprehensive classification metrics.

    Args:
        y_true (array-like): Ground truth labels
        y_pred (array-like): Predicted labels
        average (str): Averaging strategy for multi-class metrics ('macro', 'micro', 'weighted')

    Returns:
        dict: Dictionary containing:
            - accuracy (float): Overall accuracy
            - macro_f1 (float): Macro-averaged F1 score
            - macro_precision (float): Macro-averaged precision
            - macro_recall (float): Macro-averaged recall
            - cohen_kappa (float): Cohen's kappa coefficient
            - per_class_f1 (dict): F1 score per class
            - per_class_precision (dict): Precision per class
            - per_class_recall (dict): Recall per class

    Examples:
        >>> y_true = np.array([0, 1, 2, 0, 1, 2])
        >>> y_pred = np.array([0, 1, 2, 0, 2, 2])
        >>> metrics = compute_metrics(y_true, y_pred)
        >>> print(f"Accuracy: {metrics['accuracy']:.4f}")
        >>> print(f"Macro F1: {metrics['macro_f1']:.4f}")
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)

    # Per-class metrics
    per_class_f1_scores = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_class_precision_scores = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_class_recall_scores = recall_score(y_true, y_pred, average=None, zero_division=0)

    # Map to class names
    per_class_f1 = {CLASS_NAMES[i]: float(per_class_f1_scores[i]) for i in range(len(CLASS_NAMES))}
    per_class_precision = {CLASS_NAMES[i]: float(per_class_precision_scores[i]) for i in range(len(CLASS_NAMES))}
    per_class_recall = {CLASS_NAMES[i]: float(per_class_recall_scores[i]) for i in range(len(CLASS_NAMES))}

    metrics = {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'macro_precision': float(macro_precision),
        'macro_recall': float(macro_recall),
        'cohen_kappa': float(kappa),
        'per_class_f1': per_class_f1,
        'per_class_precision': per_class_precision,
        'per_class_recall': per_class_recall,
    }

    return metrics


def compute_confusion_matrix(y_true, y_pred, normalize=None):
    """Compute confusion matrix.

    Args:
        y_true (array-like): Ground truth labels
        y_pred (array-like): Predicted labels
        normalize (str, optional): Normalization mode ('true', 'pred', 'all', or None)

    Returns:
        np.ndarray: Confusion matrix of shape (num_classes, num_classes)

    Examples:
        >>> y_true = np.array([0, 1, 2, 0, 1, 2])
        >>> y_pred = np.array([0, 1, 2, 0, 2, 2])
        >>> cm = compute_confusion_matrix(y_true, y_pred)
        >>> print(cm)
    """
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    return cm


def get_classification_report(y_true, y_pred, output_dict=False):
    """Get detailed classification report.

    Args:
        y_true (array-like): Ground truth labels
        y_pred (array-like): Predicted labels
        output_dict (bool): Return report as dict instead of string

    Returns:
        str or dict: Classification report

    Examples:
        >>> y_true = np.array([0, 1, 2, 0, 1, 2])
        >>> y_pred = np.array([0, 1, 2, 0, 2, 2])
        >>> report = get_classification_report(y_true, y_pred)
        >>> print(report)
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=output_dict,
        zero_division=0,
    )
    return report


def plot_confusion_matrix(cm, save_path=None, normalize=False, figsize=(10, 8)):
    """Plot confusion matrix as a heatmap.

    Args:
        cm (np.ndarray): Confusion matrix of shape (num_classes, num_classes)
        save_path (str, optional): Path to save the plot
        normalize (bool): Normalize confusion matrix
        figsize (tuple): Figure size

    Returns:
        matplotlib.figure.Figure: Figure object (if matplotlib available)

    Examples:
        >>> cm = compute_confusion_matrix(y_true, y_pred)
        >>> plot_confusion_matrix(cm, save_path='confusion_matrix.png')
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from pathlib import Path

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            cmap = 'Blues'
        else:
            fmt = 'd'
            cmap = 'Blues'

        fig, ax = plt.subplots(figsize=figsize)

        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            square=True,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'},
            ax=ax,
        )

        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout()

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")

        return fig

    except ImportError:
        print("[WARNING] matplotlib/seaborn not available, cannot plot confusion matrix")
        return None


def compute_top_k_accuracy(y_true, y_proba, k=3):
    """Compute top-k accuracy.

    Args:
        y_true (array-like): Ground truth labels
        y_proba (array-like): Predicted probabilities of shape (n_samples, n_classes)
        k (int): Number of top predictions to consider

    Returns:
        float: Top-k accuracy

    Examples:
        >>> y_true = np.array([0, 1, 2])
        >>> y_proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]])
        >>> top3_acc = compute_top_k_accuracy(y_true, y_proba, k=3)
        >>> print(f"Top-3 Accuracy: {top3_acc:.4f}")
    """
    y_true = np.array(y_true)
    y_proba = np.array(y_proba)

    # Get top-k predictions
    top_k_preds = np.argsort(y_proba, axis=1)[:, -k:]

    # Check if true label is in top-k
    correct = np.array([y_true[i] in top_k_preds[i] for i in range(len(y_true))])

    top_k_acc = correct.mean()

    return float(top_k_acc)


def print_metrics_summary(metrics):
    """Print formatted metrics summary.

    Args:
        metrics (dict): Metrics dictionary from compute_metrics()

    Examples:
        >>> metrics = compute_metrics(y_true, y_pred)
        >>> print_metrics_summary(metrics)
    """
    print("=" * 60)
    print("METRICS SUMMARY")
    print("=" * 60)
    print(f"Overall Accuracy:     {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Macro F1-Score:       {metrics['macro_f1']:.4f}")
    print(f"Macro Precision:      {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:         {metrics['macro_recall']:.4f}")
    print(f"Cohen's Kappa:        {metrics['cohen_kappa']:.4f}")

    print("\n" + "-" * 60)
    print("PER-CLASS F1-SCORES")
    print("-" * 60)
    for class_name in CLASS_NAMES:
        f1 = metrics['per_class_f1'][class_name]
        print(f"{class_name:8s}: {f1:.4f}")

    print("=" * 60)


if __name__ == '__main__':
    # Test metrics computation
    print("Testing metrics computation...\n")

    # Create dummy predictions
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.randint(0, 9, n_samples)
    y_pred = y_true.copy()
    # Introduce some errors
    error_indices = np.random.choice(n_samples, size=int(n_samples * 0.1), replace=False)
    y_pred[error_indices] = np.random.randint(0, 9, len(error_indices))

    # Compute metrics
    metrics = compute_metrics(y_true, y_pred)
    print_metrics_summary(metrics)

    # Compute confusion matrix
    print("\nComputing confusion matrix...")
    cm = compute_confusion_matrix(y_true, y_pred)
    print(f"Confusion matrix shape: {cm.shape}")
    print(f"Total predictions: {cm.sum()}")

    # Classification report
    print("\nClassification report:")
    report = get_classification_report(y_true, y_pred)
    print(report)
