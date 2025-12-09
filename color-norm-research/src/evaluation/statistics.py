"""Statistical testing for comparing normalization methods."""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from itertools import combinations


def mcnemar_test(y_true, pred1, pred2, continuity_correction=True):
    """Perform McNemar's test for paired predictions.

    McNemar's test evaluates whether two classification methods have significantly
    different error rates on the same test set. It is based on a 2x2 contingency table
    of correct/incorrect predictions.

    Args:
        y_true (array-like): Ground truth labels of shape (N,)
        pred1 (array-like): Predictions from method 1 of shape (N,)
        pred2 (array-like): Predictions from method 2 of shape (N,)
        continuity_correction (bool): Apply continuity correction (default: True)

    Returns:
        dict: Dictionary containing:
            - statistic (float): McNemar test statistic
            - p_value (float): Two-tailed p-value
            - contingency_table (np.ndarray): 2x2 contingency table
            - method1_accuracy (float): Accuracy of method 1
            - method2_accuracy (float): Accuracy of method 2
            - n_disagreements (int): Number of samples where methods disagree

    Mathematical Details:
        Contingency table:
            [[both_correct, method1_correct_only],
             [method2_correct_only, both_incorrect]]

        Test statistic (with continuity correction):
            chi2 = (|b - c| - 1)^2 / (b + c)

        Where:
            b = method1_correct_only
            c = method2_correct_only

        Under null hypothesis (both methods have same error rate):
            chi2 ~ Chi-squared(1)

    Examples:
        >>> y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
        >>> pred1 = np.array([0, 1, 2, 0, 0, 2, 0, 1, 1])  # 7/9 correct
        >>> pred2 = np.array([0, 1, 2, 1, 1, 2, 0, 1, 2])  # 8/9 correct
        >>> result = mcnemar_test(y_true, pred1, pred2)
        >>> print(f"p-value: {result['p_value']:.4f}")
    """
    y_true = np.array(y_true)
    pred1 = np.array(pred1)
    pred2 = np.array(pred2)

    # Validate inputs
    if len(y_true) != len(pred1) or len(y_true) != len(pred2):
        raise ValueError("All arrays must have the same length")

    # Build contingency table
    # [[both_correct, method1_correct_only],
    #  [method2_correct_only, both_incorrect]]
    correct1 = (pred1 == y_true)
    correct2 = (pred2 == y_true)

    both_correct = np.sum(correct1 & correct2)
    method1_only = np.sum(correct1 & ~correct2)
    method2_only = np.sum(~correct1 & correct2)
    both_incorrect = np.sum(~correct1 & ~correct2)

    contingency = np.array([
        [both_correct, method1_only],
        [method2_only, both_incorrect]
    ], dtype=np.int64)

    # McNemar statistic: (b - c)^2 / (b + c)
    b = method1_only
    c = method2_only

    if b + c == 0:
        # No disagreement - methods are identical
        return {
            'statistic': 0.0,
            'p_value': 1.0,
            'contingency_table': contingency,
            'method1_accuracy': float(np.mean(correct1)),
            'method2_accuracy': float(np.mean(correct2)),
            'n_disagreements': 0,
            'significant': False,
        }

    # Apply continuity correction (recommended for small samples)
    if continuity_correction:
        statistic = (abs(b - c) - 1) ** 2 / (b + c)
    else:
        statistic = (b - c) ** 2 / (b + c)

    # Compute p-value (two-tailed test)
    p_value = 1 - chi2.cdf(statistic, df=1)

    # Compute accuracies
    method1_accuracy = float(np.mean(correct1))
    method2_accuracy = float(np.mean(correct2))

    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'contingency_table': contingency,
        'method1_accuracy': method1_accuracy,
        'method2_accuracy': method2_accuracy,
        'n_disagreements': int(b + c),
        'significant': None,  # Will be set by pairwise comparison
    }


def run_pairwise_mcnemar(methods_dict, y_true, alpha=0.05, continuity_correction=True):
    """Run pairwise McNemar tests with Bonferroni correction.

    Args:
        methods_dict (dict): Dictionary mapping method name to predictions array
            Example: {'baseline': pred_baseline, 'macenko': pred_macenko, ...}
        y_true (array-like): Ground truth labels
        alpha (float): Significance level (default: 0.05)
        continuity_correction (bool): Apply continuity correction (default: True)

    Returns:
        pd.DataFrame: Results table with columns:
            - Method1: Name of first method
            - Method2: Name of second method
            - Accuracy1: Accuracy of method 1
            - Accuracy2: Accuracy of method 2
            - Statistic: McNemar test statistic
            - P-value: Raw p-value
            - Significant: Whether result is significant after Bonferroni correction
            - Alpha_Bonferroni: Corrected significance threshold

    Examples:
        >>> methods = {
        ...     'baseline': np.array([0, 1, 2, 0, 1]),
        ...     'macenko': np.array([0, 1, 2, 0, 2]),
        ...     'reinhard': np.array([0, 1, 2, 1, 2]),
        ... }
        >>> y_true = np.array([0, 1, 2, 0, 2])
        >>> results_df = run_pairwise_mcnemar(methods, y_true)
        >>> print(results_df)
    """
    y_true = np.array(y_true)
    method_names = list(methods_dict.keys())

    # Number of pairwise comparisons
    num_comparisons = len(list(combinations(method_names, 2)))

    # Bonferroni correction
    bonferroni_alpha = alpha / num_comparisons

    results = []

    for method1, method2 in combinations(method_names, 2):
        pred1 = methods_dict[method1]
        pred2 = methods_dict[method2]

        # Run McNemar test
        result = mcnemar_test(y_true, pred1, pred2, continuity_correction=continuity_correction)

        # Check significance with Bonferroni correction
        is_significant = result['p_value'] < bonferroni_alpha

        results.append({
            'Method1': method1,
            'Method2': method2,
            'Accuracy1': result['method1_accuracy'],
            'Accuracy2': result['method2_accuracy'],
            'Acc_Diff': result['method2_accuracy'] - result['method1_accuracy'],
            'Statistic': result['statistic'],
            'P-value': result['p_value'],
            'Significant': 'Yes' if is_significant else 'No',
            'Alpha_Bonferroni': bonferroni_alpha,
        })

    results_df = pd.DataFrame(results)

    return results_df


def print_mcnemar_results(results_df, title="McNemar Test Results"):
    """Print formatted McNemar test results.

    Args:
        results_df (pd.DataFrame): Results from run_pairwise_mcnemar()
        title (str): Title for the results table
    """
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    # Print alpha information
    if len(results_df) > 0:
        alpha_bonf = results_df['Alpha_Bonferroni'].iloc[0]
        num_comparisons = len(results_df)
        original_alpha = alpha_bonf * num_comparisons
        print(f"Number of comparisons: {num_comparisons}")
        print(f"Original alpha: {original_alpha:.4f}")
        print(f"Bonferroni-corrected alpha: {alpha_bonf:.6f}")

    print("\n" + "-" * 100)

    # Print table
    for idx, row in results_df.iterrows():
        print(f"\n{row['Method1']} vs {row['Method2']}:")
        print(f"  Accuracy: {row['Accuracy1']:.4f} vs {row['Accuracy2']:.4f} (diff: {row['Acc_Diff']:+.4f})")
        print(f"  McNemar statistic: {row['Statistic']:.4f}")
        print(f"  P-value: {row['P-value']:.6f}")
        print(f"  Significant: {row['Significant']}")

        if row['Significant'] == 'Yes':
            if row['Acc_Diff'] > 0:
                print(f"  --> {row['Method2']} is significantly better than {row['Method1']}")
            else:
                print(f"  --> {row['Method1']} is significantly better than {row['Method2']}")

    print("\n" + "=" * 100)


def compute_effect_size(y_true, pred1, pred2):
    """Compute effect size (difference in error rates) between two methods.

    Args:
        y_true (array-like): Ground truth labels
        pred1 (array-like): Predictions from method 1
        pred2 (array-like): Predictions from method 2

    Returns:
        dict: Dictionary containing:
            - accuracy_diff (float): Difference in accuracy (method2 - method1)
            - error_rate_diff (float): Difference in error rate (method1 - method2)
            - relative_error_reduction (float): Relative reduction in error rate

    Examples:
        >>> y_true = np.array([0, 1, 2, 0, 1])
        >>> pred1 = np.array([0, 1, 2, 1, 1])  # 80% accuracy
        >>> pred2 = np.array([0, 1, 2, 0, 1])  # 100% accuracy
        >>> effect = compute_effect_size(y_true, pred1, pred2)
        >>> print(f"Accuracy improvement: {effect['accuracy_diff']:.2%}")
    """
    y_true = np.array(y_true)
    pred1 = np.array(pred1)
    pred2 = np.array(pred2)

    acc1 = np.mean(pred1 == y_true)
    acc2 = np.mean(pred2 == y_true)

    error1 = 1 - acc1
    error2 = 1 - acc2

    accuracy_diff = acc2 - acc1
    error_rate_diff = error1 - error2

    # Relative error reduction: (error1 - error2) / error1
    if error1 > 0:
        relative_error_reduction = error_rate_diff / error1
    else:
        relative_error_reduction = 0.0

    return {
        'accuracy_diff': float(accuracy_diff),
        'error_rate_diff': float(error_rate_diff),
        'relative_error_reduction': float(relative_error_reduction),
    }


if __name__ == '__main__':
    # Test McNemar's test
    print("Testing McNemar's test implementation...\n")

    # Create synthetic data
    np.random.seed(42)
    n_samples = 1000

    # Ground truth
    y_true = np.random.randint(0, 9, n_samples)

    # Method 1: 85% accuracy
    pred1 = y_true.copy()
    error_idx1 = np.random.choice(n_samples, size=int(n_samples * 0.15), replace=False)
    pred1[error_idx1] = np.random.randint(0, 9, len(error_idx1))

    # Method 2: 90% accuracy
    pred2 = y_true.copy()
    error_idx2 = np.random.choice(n_samples, size=int(n_samples * 0.10), replace=False)
    pred2[error_idx2] = np.random.randint(0, 9, len(error_idx2))

    # Method 3: 88% accuracy
    pred3 = y_true.copy()
    error_idx3 = np.random.choice(n_samples, size=int(n_samples * 0.12), replace=False)
    pred3[error_idx3] = np.random.randint(0, 9, len(error_idx3))

    # Single comparison
    print("Single pairwise test (Method 1 vs Method 2):")
    result = mcnemar_test(y_true, pred1, pred2)
    print(f"  Accuracy: {result['method1_accuracy']:.4f} vs {result['method2_accuracy']:.4f}")
    print(f"  Statistic: {result['statistic']:.4f}")
    print(f"  P-value: {result['p_value']:.6f}")
    print(f"  Contingency table:\n{result['contingency_table']}")

    # Multiple comparisons with Bonferroni correction
    print("\n" + "-" * 100)
    methods = {
        'baseline': pred1,
        'method_a': pred2,
        'method_b': pred3,
    }

    results_df = run_pairwise_mcnemar(methods, y_true, alpha=0.05)
    print_mcnemar_results(results_df, title="Pairwise McNemar Tests (Bonferroni Corrected)")

    # Effect size
    print("\nEffect size (baseline vs method_a):")
    effect = compute_effect_size(y_true, pred1, pred2)
    print(f"  Accuracy difference: {effect['accuracy_diff']:.4f} ({effect['accuracy_diff']*100:+.2f}%)")
    print(f"  Relative error reduction: {effect['relative_error_reduction']:.2%}")
