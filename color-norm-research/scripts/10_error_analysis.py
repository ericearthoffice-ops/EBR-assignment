"""Error analysis script.

This script:
1. Loads predictions from all methods
2. Identifies hard examples (where all methods fail)
3. Identifies disagreement cases (where methods differ)
4. Analyzes per-class error rates
5. Analyzes common misclassification patterns
6. Computes pairwise agreement between methods
7. Visualizes example failure cases (Saves images of hard examples)

Expected runtime: ~5-10 minutes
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
from PIL import Image
from collections import Counter
from sklearn.metrics import confusion_matrix

from config.paths import RESULTS_ROOT, CLASS_NAMES, TEST_DATASET_ROOT
from config.experiment_config import EXPERIMENTS
from src.data.dataset import CRCDataset
from src.normalization.normalizer import NormalizerWrapper
from src.visualization import (
    save_figure, set_plot_style, plot_heatmap,
    load_all_predictions, compute_agreement_matrix,
    get_class_palette
)


def find_hard_examples(
    predictions_dict: dict,
    labels: np.ndarray,
    n_examples: int = 50
) -> tuple:
    """Find samples where all methods fail."""
    n_samples = len(labels)
    n_methods = len(predictions_dict)

    # Count how many methods got each sample correct
    correctness_count = np.zeros(n_samples)

    for preds in predictions_dict.values():
        correct = (preds == labels)
        correctness_count += correct

    # Find samples where all methods failed (count == 0)
    all_failed_idx = np.where(correctness_count == 0)[0]

    # Find samples where only one method succeeded (count == 1)
    one_success_idx = np.where(correctness_count == 1)[0]

    # Combine and take top n_examples
    hard_idx = np.concatenate([all_failed_idx, one_success_idx])

    if len(hard_idx) > n_examples:
        # Shuffle and take n_examples
        np.random.seed(42)
        hard_idx = np.random.choice(hard_idx, size=n_examples, replace=False)

    return hard_idx, correctness_count


def find_disagreement_cases(
    predictions_dict: dict,
    labels: np.ndarray,
    n_examples: int = 50
) -> tuple:
    """Find samples where methods disagree."""
    n_samples = len(labels)
    methods = list(predictions_dict.keys())

    # Create matrix of predictions: (n_samples, n_methods)
    pred_matrix = np.array([predictions_dict[m] for m in methods]).T

    # Compute variance in predictions for each sample
    variance = np.var(pred_matrix, axis=1)

    # Get top n_examples with highest variance
    disagreement_idx = np.argsort(variance)[-n_examples:]

    return disagreement_idx, variance


def analyze_per_class_errors(
    predictions_dict: dict,
    labels: np.ndarray
) -> pd.DataFrame:
    """Compute error rates per class per method."""
    data = []

    for method, preds in predictions_dict.items():
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_mask = (labels == class_idx)
            n_samples = class_mask.sum()

            if n_samples == 0:
                continue

            class_preds = preds[class_mask]
            class_labels = labels[class_mask]
            errors = (class_preds != class_labels).sum()
            error_rate = errors / n_samples

            data.append({
                'Method': method,
                'Class': class_name,
                'Num_Samples': n_samples,
                'Errors': errors,
                'Error_Rate': error_rate,
                'Accuracy': 1 - error_rate
            })

    return pd.DataFrame(data)


def analyze_confusion_patterns(
    predictions: np.ndarray,
    labels: np.ndarray,
    top_k: int = 10
) -> pd.DataFrame:
    """Find which class pairs are most confused."""
    confusion_pairs = []

    for true_label, pred_label in zip(labels, predictions):
        if true_label != pred_label:
            confusion_pairs.append((true_label, pred_label))

    pair_counts = Counter(confusion_pairs)
    top_pairs = pair_counts.most_common(top_k)

    data = []
    for (true_idx, pred_idx), count in top_pairs:
        data.append({
            'True_Class': CLASS_NAMES[true_idx],
            'Predicted_Class': CLASS_NAMES[pred_idx],
            'Count': count,
            'Percentage': count / len(labels) * 100
        })

    return pd.DataFrame(data)


def plot_error_by_class(error_df: pd.DataFrame, save_path: Path):
    """Plot per-class error rates as grouped bar chart."""
    pivot_df = error_df.pivot(index='Class', columns='Method', values='Error_Rate')
    fig, ax = plt.subplots(figsize=(14, 7))
    pivot_df.plot(kind='bar', ax=ax, width=0.8, edgecolor='black', linewidth=1)
    ax.set_title('Per-Class Error Rates', fontsize=15, fontweight='bold')
    ax.set_ylim([0, 1.0])
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_confusion_patterns(confusion_df: pd.DataFrame, save_path: Path, title: str):
    """Plot bar chart of top confusion patterns."""
    fig, ax = plt.subplots(figsize=(12, 8))
    labels = [f"{row['True_Class']} → {row['Predicted_Class']}" for _, row in confusion_df.iterrows()]
    bars = ax.barh(range(len(labels)), confusion_df['Count'], color='salmon', edgecolor='black')
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title(title, fontsize=15, fontweight='bold')
    
    for i, (bar, count) in enumerate(zip(bars, confusion_df['Count'])):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height() / 2,
               f' {count}', ha='left', va='center', fontweight='bold')
               
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_method_agreement_matrix(predictions_dict: dict, save_path: Path):
    """Plot heatmap of pairwise agreement rates."""
    agreement_df = compute_agreement_matrix(predictions_dict)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(agreement_df, annot=True, fmt='.4f', cmap='YlGnBu', ax=ax, vmin=0, vmax=1)
    ax.set_title('Pairwise Agreement Rates', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()


def plot_hard_examples_distribution(correctness_count: np.ndarray, n_methods: int, save_path: Path):
    """Plot distribution of correctness counts."""
    fig, ax = plt.subplots(figsize=(10, 6))
    counts = [np.sum(correctness_count == i) for i in range(n_methods + 1)]
    ax.bar(range(n_methods + 1), counts, color='teal')
    ax.set_xlabel('Number of Methods Correct')
    ax.set_ylabel('Number of Samples')
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close()

def save_hard_example_images(hard_idx, predictions_dict, output_dir):
    """Save visualization of hard examples."""
    print(f"Saving {len(hard_idx)} hard example images...")
    
    # 1. Load Dataset to access images
    dataset = CRCDataset(root_dir=TEST_DATASET_ROOT, transform=None)
    
    # 2. Pre-load normalizers
    methods = list(predictions_dict.keys())
    normalizers = {}
    for method in methods:
        if method != 'baseline':
            target_path = EXPERIMENTS[method]['save_dir'] / 'target_image.tif'
            if target_path.exists():
                normalizers[method] = NormalizerWrapper.from_target_image(
                    method_name=EXPERIMENTS[method]['normalization_method'],
                    target_image_path=target_path
                )
    
    # 3. Iterate and Save
    save_dir = output_dir / 'hard_examples_viz'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    for i, idx in enumerate(hard_idx):
        # Load original image
        img, true_label_idx, _ = dataset[idx]
        true_label = dataset.idx_to_class[true_label_idx]
        
        # Create figure
        n_cols = len(methods) + 1 # Original + Methods
        fig, axes = plt.subplots(1, n_cols, figsize=(n_cols*3, 4))
        
        # Plot Original
        axes[0].imshow(img)
        axes[0].set_title(f"Original\nGT: {true_label}")
        axes[0].axis('off')
        
        # Plot Methods
        for m_idx, method in enumerate(methods):
            ax = axes[m_idx + 1]
            pred_idx = predictions_dict[method][idx]
            pred_label = dataset.idx_to_class[pred_idx]
            
            # Normalize if needed
            if method in normalizers:
                disp_img = normalizers[method].transform(img)
            else:
                disp_img = img
                
            ax.imshow(disp_img)
            correct = (pred_idx == true_label_idx)
            color = 'green' if correct else 'red'
            ax.set_title(f"{method.upper()}\nPred: {pred_label}", color=color, fontweight='bold')
            ax.axis('off')
            
        plt.tight_layout()
        plt.savefig(save_dir / f"hard_example_{idx}_gt_{true_label}.png")
        plt.close()
        
        if i >= 19: # Limit to 20 images
            break

def main():
    print("\n" + "=" * 80)
    print("ERROR ANALYSIS")
    print("=" * 80)

    set_plot_style('whitegrid', 'paper', font_scale=1.2)

    output_dir = RESULTS_ROOT / 'error_analysis'
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_cases_dir = output_dir / 'failure_cases'
    failure_cases_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")

    print("\n" + "-" * 80)
    print("Loading predictions...")
    predictions_dir = RESULTS_ROOT / 'predictions'
    methods = ['baseline', 'macenko', 'reinhard', 'vahadane']

    predictions_dict, labels = load_all_predictions(predictions_dir, methods)

    if len(predictions_dict) == 0:
        print("\n[ERROR] No predictions found. Please run script 06 first.")
        return 1

    print(f"Loaded predictions for: {list(predictions_dict.keys())}")
    print(f"Number of test samples: {len(labels):,}")

    print("\n" + "=" * 80)
    print("PERFORMING ERROR ANALYSIS")
    print("=" * 80)

    # 1. Find hard examples
    print("\n1. Finding hard examples...")
    hard_idx, correctness_count = find_hard_examples(predictions_dict, labels, n_examples=50)
    print(f"  Found {len(hard_idx)} hard examples")
    
    # SAVE HARD EXAMPLES VISUALIZATION
    save_hard_example_images(hard_idx, predictions_dict, output_dir)

    # 2. Find disagreement cases
    print("\n2. Finding disagreement cases...")
    disagreement_idx, variance = find_disagreement_cases(predictions_dict, labels, n_examples=50)

    # 3. Per-class error analysis
    print("\n3. Analyzing per-class error rates...")
    error_df = analyze_per_class_errors(predictions_dict, labels)
    error_df.to_csv(output_dir / 'per_class_errors.csv', index=False)

    # 4. Confusion pattern analysis
    print("\n4. Analyzing confusion patterns...")
    for method, preds in predictions_dict.items():
        confusion_df = analyze_confusion_patterns(preds, labels, top_k=10)
        confusion_df.to_csv(output_dir / f'{method}_confusion_patterns.csv', index=False)

    # 5. Method agreement analysis
    print("\n5. Computing pairwise agreement...")
    agreement_df = compute_agreement_matrix(predictions_dict)
    agreement_df.to_csv(output_dir / 'method_agreement.csv')

    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    plot_error_by_class(error_df, output_dir / 'error_by_class.png')

    for method, preds in predictions_dict.items():
        confusion_df = analyze_confusion_patterns(preds, labels, top_k=10)
        plot_confusion_patterns(
            confusion_df,
            output_dir / f'{method}_confusion_patterns.png',
            title=f"Top Misclassifications - {method.upper()}"
        )

    plot_method_agreement_matrix(predictions_dict, output_dir / 'method_agreement_matrix.png')

    plot_hard_examples_distribution(
        correctness_count,
        len(predictions_dict),
        output_dir / 'sample_difficulty_distribution.png'
    )

    print("\n" + "=" * 80)
    print("ERROR ANALYSIS COMPLETE")
    print("=" * 80)
    return 0


if __name__ == '__main__':
    sys.exit(main())
