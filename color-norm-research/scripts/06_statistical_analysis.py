"""Statistical analysis of normalization methods using McNemar's test.

This script:
1. Loads all trained models (baseline, macenko, reinhard, vahadane)
2. Evaluates them on the CRC-VAL-HE-7K test set
3. Runs Cochran's Q test (Omnibus)
4. Runs pairwise McNemar tests with Bonferroni correction and Effect Sizes (Cohen's h)
5. Generates comparison tables and plots
6. Saves results to results/statistical_tests/

Expected runtime: ~10 minutes (inference on 7,180 test images × 4 methods)
"""

import sys
from pathlib import Path
import math

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import pandas as pd
from scipy import stats
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.paths import TEST_DATASET_ROOT, RESULTS_ROOT
from config.model_config import TRAINING_CONFIG
from config.experiment_config import EXPERIMENTS, STATISTICAL_CONFIG, EVALUATION_CONFIG
from src.data.dataset import CRCDataset
from src.data.transforms import get_val_transforms
from src.models.resnet import ResNet18Classifier
from src.normalization.normalizer import NormalizerWrapper
from src.training.metrics import compute_metrics, print_metrics_summary, compute_confusion_matrix, plot_confusion_matrix
from src.evaluation.statistics import run_pairwise_mcnemar, print_mcnemar_results, compute_effect_size


def load_model(experiment_name, device='cuda'):
    """Load trained model from checkpoint.

    Args:
        experiment_name (str): Name of experiment ('baseline', 'macenko', etc.)
        device (str): Device to load model onto

    Returns:
        nn.Module: Loaded model in eval mode
    """
    experiment_config = EXPERIMENTS[experiment_name]
    checkpoint_path = experiment_config['save_dir'] / 'checkpoints' / 'best.pth'

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Please train {experiment_name} model first."
        )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Create model
    model = ResNet18Classifier(
        num_classes=checkpoint['config']['num_classes'],
        pretrained=False,
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Loaded {experiment_name} model from {checkpoint_path}")
    print(f"  Best validation F1: {checkpoint['best_val_metric']:.4f}")
    print(f"  Trained for {checkpoint['epoch']} epochs")

    return model


def evaluate_model(model, test_loader, device='cuda'):
    """Evaluate model on test set.

    Args:
        model (nn.Module): Model to evaluate
        test_loader (DataLoader): Test data loader
        device (str): Device for evaluation

    Returns:
        tuple: (predictions, labels, metrics)
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels, _ in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Compute metrics
    metrics = compute_metrics(all_labels, all_preds)

    return all_preds, all_labels, metrics


def cochran_q_test(predictions_dict, labels):
    """Run Cochran's Q test for differences among multiple classifiers.
    
    H0: There is no difference in the accuracy of the classifiers.
    H1: There is a significant difference in at least one pair of classifiers.
    
    Args:
        predictions_dict (dict): Dictionary of {method_name: predictions_array}
        labels (array): Ground truth labels
        
    Returns:
        tuple: (q_statistic, p_value)
    """
    methods = list(predictions_dict.keys())
    k = len(methods) # Number of treatments
    n = len(labels)  # Number of subjects
    
    # Create binary matrix (1=Correct, 0=Incorrect)
    data = np.zeros((n, k))
    
    for i, method in enumerate(methods):
        preds = predictions_dict[method]
        # 1 if correct, 0 if wrong
        data[:, i] = (preds == labels).astype(int)
        
    # Column totals (successes per method)
    C = np.sum(data, axis=0)
    
    # Row totals (successes per sample across methods)
    R = np.sum(data, axis=1)
    
    # Cochran's Q formula
    numerator = (k - 1) * (k * np.sum(C**2) - np.sum(C)**2)
    denominator = k * np.sum(R) - np.sum(R**2)
    
    if denominator == 0:
        return 0.0, 1.0
        
    Q = numerator / denominator
    
    # Degrees of freedom = k - 1
    df = k - 1
    
    # p-value from Chi-squared distribution
    p_value = stats.chi2.sf(Q, df)
    
    return Q, p_value


def calculate_cohens_h(p1, p2):
    """Calculate Cohen's h effect size for difference between two proportions.
    
    h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))
    """
    return 2 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def main():
    """Main function for statistical analysis."""
    print("\n" + "=" * 80)
    print("STATISTICAL ANALYSIS OF COLOR NORMALIZATION METHODS")
    print("=" * 80)

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("\n[ERROR] CUDA is not available.")
        return 1

    device = 'cuda'
    print(f"Device: {device}")

    # Create results directory
    results_dir = RESULTS_ROOT / 'statistical_tests'
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results directory: {results_dir}")

    # Methods to evaluate
    methods_to_eval = ['baseline', 'macenko', 'reinhard', 'vahadane']

    # Check which models are available
    available_methods = []
    for method in methods_to_eval:
        checkpoint_path = EXPERIMENTS[method]['save_dir'] / 'checkpoints' / 'best.pth'
        if checkpoint_path.exists():
            available_methods.append(method)
        else:
            print(f"\n[WARNING] {method} model not found, skipping")

    if len(available_methods) < 2:
        print("\n[ERROR] Need at least 2 trained models for comparison")
        return 1

    print(f"\nAvailable methods: {available_methods}")

    # Create test dataset
    print("\n" + "-" * 80)
    print("Loading test dataset...")

    test_transforms = get_val_transforms()
    
    # Results storage
    all_predictions = {}
    all_metrics = {}

    # Evaluate each method
    for method_name in available_methods:
        print("\n" + "=" * 80)
        print(f"Evaluating {method_name.upper()} method")
        print("=" * 80)

        # Create normalizer if needed
        normalizer = None
        if method_name != 'baseline':
            target_path = EXPERIMENTS[method_name]['save_dir'] / 'target_image.tif'
            if target_path.exists():
                normalizer = NormalizerWrapper.from_target_image(
                    method_name=EXPERIMENTS[method_name]['normalization_method'],
                    target_image_path=target_path,
                )
                print(f"Normalizer: {normalizer}")

        # Create test dataset
        test_dataset = CRCDataset(
            root_dir=TEST_DATASET_ROOT,
            normalizer=normalizer,
            transform=test_transforms,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=EVALUATION_CONFIG['batch_size'],
            shuffle=False,
            num_workers=EVALUATION_CONFIG['num_workers'],
        )

        print(f"Test samples: {len(test_dataset):,}")

        # Load model
        model = load_model(method_name, device=device)

        # Evaluate
        predictions, labels, metrics = evaluate_model(model, test_loader, device=device)

        # Store results
        all_predictions[method_name] = predictions
        all_metrics[method_name] = metrics

        # Print metrics
        print(f"\n{method_name.upper()} Test Results:")
        print_metrics_summary(metrics)

        # Save predictions
        pred_save_path = RESULTS_ROOT / 'predictions' / f'{method_name}_predictions.npz'
        pred_save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            pred_save_path,
            predictions=predictions,
            labels=labels,
        )
        print(f"\nPredictions saved to: {pred_save_path}")

        # Compute and save confusion matrix
        if EVALUATION_CONFIG['save_confusion_matrix']:
            cm = compute_confusion_matrix(labels, predictions, normalize=None)
            cm_path = RESULTS_ROOT / 'confusion_matrices' / f'{method_name}_confusion_matrix.png'
            cm_path.parent.mkdir(parents=True, exist_ok=True)
            plot_confusion_matrix(cm, save_path=cm_path, normalize=False)

    y_true = labels
    
    # ---------------------------------------------------------
    # 1. Cochran's Q Test (Omnibus)
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("OMNIBUS TEST (Cochran's Q)")
    print("=" * 80)
    
    Q_stat, Q_p = cochran_q_test(all_predictions, y_true)
    print(f"Cochran's Q Statistic: {Q_stat:.4f}")
    print(f"p-value: {Q_p:.4e}")
    if Q_p < 0.05:
        print("Result: SIGNIFICANT differences found among methods (p < 0.05)")
    else:
        print("Result: NO significant difference found among methods (p >= 0.05)")

    # ---------------------------------------------------------
    # 2. Pairwise Comparisons (McNemar + Effect Sizes)
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("PAIRWISE COMPARISONS (McNemar + Effect Sizes)")
    print("=" * 80)
    
    # Run pairwise McNemar tests
    results_df = run_pairwise_mcnemar(
        all_predictions,
        y_true,
        alpha=STATISTICAL_CONFIG['alpha'],
        continuity_correction=STATISTICAL_CONFIG['mcnemar_continuity_correction'],
    )
    
    # Calculate Effect Sizes (Cohen's h for Accuracy difference)
    cohen_h_list = []
    
    print("\nEffect Sizes (Cohen's h based on Accuracy):")
    for idx, row in results_df.iterrows():
        m1 = row['Method1']
        m2 = row['Method2']
        acc1 = all_metrics[m1]['accuracy']
        acc2 = all_metrics[m2]['accuracy']
        
        # Cohen's h
        h_val = calculate_cohens_h(acc1, acc2)
        cohen_h_list.append(h_val)
        
        magnitude = "Negligible"
        abs_h = abs(h_val)
        if abs_h >= 0.8: magnitude = "Large"
        elif abs_h >= 0.5: magnitude = "Medium"
        elif abs_h >= 0.2: magnitude = "Small"
        
        print(f"  {m1} vs {m2}: h = {h_val:.4f} ({magnitude}) | Acc Diff: {acc1-acc2:.4f}")

    results_df['Cohens_h'] = cohen_h_list

    # Print results
    print_mcnemar_results(results_df, title="Pairwise McNemar Tests (Bonferroni Corrected)")

    # Save results
    results_csv_path = results_dir / 'mcnemar_results.csv'
    results_df.to_csv(results_csv_path, index=False)
    print(f"\nResults saved to: {results_csv_path}")

    # Create summary table
    summary_data = []
    for method_name in available_methods:
        metrics = all_metrics[method_name]
        summary_data.append({
            'Method': method_name,
            'Accuracy': metrics['accuracy'],
            'Macro_F1': metrics['macro_f1'],
            'Cohen_Kappa': metrics['cohen_kappa'],
        })

    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values('Macro_F1', ascending=False)
    
    # Add Cochran's Q result to summary metadata
    with open(results_dir / 'omnibus_test.txt', 'w') as f:
        f.write(f"Cochran's Q Test Results\n")
        f.write(f"Methods: {available_methods}\n")
        f.write(f"Q-statistic: {Q_stat:.4f}\n")
        f.write(f"p-value: {Q_p:.4e}\n")
        f.write(f"Significant: {Q_p < 0.05}\n")

    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    # Save summary
    summary_path = results_dir / 'summary.csv'
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary saved to: {summary_path}")

    # Hypothesis testing check
    print("\n" + "=" * 80)
    print("HYPOTHESIS VALIDATION")
    print("=" * 80)

    if 'baseline' in all_predictions:
        baseline_acc = all_metrics['baseline']['accuracy']
        print(f"Baseline accuracy: {baseline_acc:.4f} ({baseline_acc*100:.2f}%)")
        print(f"\nHypothesis: Normalization improves accuracy by >= 5 percentage points")

        for method_name in available_methods:
            if method_name == 'baseline':
                continue

            method_acc = all_metrics[method_name]['accuracy']
            improvement = method_acc - baseline_acc

            print(f"\n{method_name.capitalize()}:")
            print(f"  Accuracy: {method_acc:.4f} ({method_acc*100:.2f}%)")
            print(f"  Improvement: {improvement:+.4f} ({improvement*100:+.2f}%)")

            if improvement >= 0.05:
                print(f"  Hypothesis: SUPPORTED (>= 5%p improvement)")
            else:
                print(f"  Hypothesis: NOT SUPPORTED (< 5%p improvement)")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"All results saved to: {RESULTS_ROOT}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
