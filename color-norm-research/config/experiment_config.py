"""Experiment-specific configuration for each normalization method."""

from pathlib import Path
from config.paths import EXPERIMENT_ROOT

# Experiment configurations
EXPERIMENTS = {
    'baseline': {
        'name': 'baseline',
        'normalization_method': None,  # No normalization
        'save_dir': EXPERIMENT_ROOT / 'baseline',
        'description': 'Baseline (no color normalization)',
    },
    'macenko': {
        'name': 'macenko',
        'normalization_method': 'macenko',
        'save_dir': EXPERIMENT_ROOT / 'macenko',
        'description': 'Macenko stain normalization',
    },
    'reinhard': {
        'name': 'reinhard',
        'normalization_method': 'reinhard',
        'save_dir': EXPERIMENT_ROOT / 'reinhard',
        'description': 'Reinhard color normalization',
    },
    'vahadane': {
        'name': 'vahadane',
        'normalization_method': 'vahadane',
        'save_dir': EXPERIMENT_ROOT / 'vahadane',
        'description': 'Vahadane stain normalization',
    },
}

# Target image selection parameters
TARGET_SELECTION_CONFIG = {
    'samples_per_class': 100,  # Sample 100 images per class (900 total)
    'random_seed': 42,
    'color_features': ['mean_r', 'mean_g', 'mean_b', 'std_r', 'std_g', 'std_b'],  # 6D color space
    'selection_method': 'median_distance',  # Select image closest to median color profile
}

# Evaluation parameters
EVALUATION_CONFIG = {
    'batch_size': 64,  # Larger batch size for inference (no gradients)
    'num_workers': 4,
    'save_predictions': True,
    'save_confusion_matrix': True,
}

# Statistical testing parameters
STATISTICAL_CONFIG = {
    'alpha': 0.05,  # Significance level
    'num_comparisons': 6,  # Baseline vs 3 methods + 3 pairwise = 6 comparisons
    'bonferroni_alpha': 0.05 / 6,  # 0.0083 (corrected alpha)
    'mcnemar_continuity_correction': True,  # Apply continuity correction
}
