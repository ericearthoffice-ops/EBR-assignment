"""Model and training configuration."""

import numpy as np
from config.paths import TRAIN_CLASS_COUNTS, NUM_CLASSES

# Training hyperparameters
TRAINING_CONFIG = {
    # Model architecture
    'num_classes': NUM_CLASSES,
    'pretrained': True,  # Use ImageNet pretrained weights

    # Training parameters
    'batch_size': 32,  # Fits in 4GB VRAM with mixed precision
    'epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,

    # Data loading
    'num_workers': 0,  # Changed from 4 to 0 to avoid MemoryError with multiprocessing
    'pin_memory': True,

    # Mixed precision training (for RTX 3050 4GB VRAM)
    'mixed_precision': True,

    # Train/validation split
    'val_split': 0.2,  # 80/20 split
    'random_seed': 42,

    # Learning rate scheduler
    'scheduler_patience': 5,  # ReduceLROnPlateau patience
    'scheduler_factor': 0.5,  # LR reduction factor
    'scheduler_min_lr': 1e-7,

    # Early stopping
    'early_stopping_patience': 10,  # Stop if no improvement for 10 epochs
    'early_stopping_metric': 'macro_f1',  # Monitor macro F1-score

    # Checkpointing
    'save_best_only': True,
    'checkpoint_metric': 'macro_f1',  # Save checkpoint with best macro F1

    # Class weights for imbalanced dataset
    'class_weights': None,  # Will be computed dynamically
}

# Compute class weights inversely proportional to class frequency
def compute_class_weights():
    """Compute balanced class weights for cross-entropy loss."""
    counts = np.array([TRAIN_CLASS_COUNTS[cls] for cls in sorted(TRAIN_CLASS_COUNTS.keys())])
    total = counts.sum()
    weights = total / (len(counts) * counts)
    return weights.tolist()

TRAINING_CONFIG['class_weights'] = compute_class_weights()

# ImageNet normalization (standard for pretrained ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    'horizontal_flip_prob': 0.5,
    'vertical_flip_prob': 0.5,
    'rotation_degrees': 90,  # Random rotation in [0, 90] degrees
    'color_augmentation': False,  # IMPORTANT: No color augmentation (would confound normalization)
}
