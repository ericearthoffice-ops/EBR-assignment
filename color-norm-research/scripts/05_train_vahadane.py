"""Train model with Vahadane stain normalization.

This script trains a ResNet18 classifier with Vahadane stain normalization applied
on-the-fly during training.

Vahadane method: Dictionary learning-based stain separation.
Reference: Vahadane et al. (2016) "Structure-Preserving Color Normalization and Sparse Stain Separation for Histological Images"

NOTE: Vahadane normalizer may be unstable with scikit-learn > 0.23.0

Expected training time: ~33 hours (50 epochs × ~40 min/epoch)
Expected GPU memory: ~2.8 GB (with mixed precision)
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from config.paths import TRAIN_DATASET_ROOT
from config.model_config import TRAINING_CONFIG
from config.experiment_config import EXPERIMENTS
from src.data.dataset import CRCDataset, create_train_val_split
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.resnet import ResNet18Classifier
from src.normalization.normalizer import NormalizerWrapper
from src.training.trainer import Trainer


def main():
    """Main training function for Vahadane normalization."""
    print("\n" + "=" * 80)
    print("VAHADANE NORMALIZATION TRAINING")
    print("=" * 80)

    # Experiment configuration
    experiment_config = EXPERIMENTS['vahadane']
    save_dir = experiment_config['save_dir']
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nExperiment: {experiment_config['name']}")
    print(f"Description: {experiment_config['description']}")
    print(f"Save directory: {save_dir}")

    # Check target image exists
    target_image_path = save_dir / 'target_image.tif'
    if not target_image_path.exists():
        print(f"\n[ERROR] Target image not found: {target_image_path}")
        print("Please run scripts/01_select_target_image.py first")
        return 1

    print(f"Target image: {target_image_path}")

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("\n[ERROR] CUDA is not available. GPU is required for training.")
        print("Please resolve PyTorch DLL issue before training.")
        return 1

    device = 'cuda'
    print(f"\nDevice: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # Create normalizer (with warning about potential instability)
    print("\n" + "-" * 80)
    print("Creating Vahadane normalizer...")
    print("[WARNING] Vahadane normalizer may be unstable with scikit-learn > 0.23.0")

    try:
        normalizer = NormalizerWrapper.from_target_image(
            method_name='vahadane',
            target_image_path=target_image_path,
        )
        print(f"Normalizer: {normalizer}")
    except Exception as e:
        print(f"\n[ERROR] Failed to create Vahadane normalizer: {e}")
        print("This is a known issue with scikit-learn compatibility.")
        print("Consider skipping Vahadane and proceeding with Macenko/Reinhard only.")
        return 1

    # Create full dataset with normalization
    print("\n" + "-" * 80)
    print("Loading dataset...")
    full_dataset = CRCDataset(
        root_dir=TRAIN_DATASET_ROOT,
        normalizer=normalizer,  # Apply Vahadane normalization
        transform=None,
    )

    print(f"Total images: {len(full_dataset):,}")

    # Create stratified train/val split
    print("\n" + "-" * 80)
    print("Creating train/validation split...")
    train_indices, val_indices = create_train_val_split(
        full_dataset,
        val_split=TRAINING_CONFIG['val_split'],
        random_seed=TRAINING_CONFIG['random_seed'],
    )

    print(f"Training samples: {len(train_indices):,}")
    print(f"Validation samples: {len(val_indices):,}")

    # Create datasets with transforms
    train_transforms = get_train_transforms()
    val_transforms = get_val_transforms()

    train_dataset = CRCDataset(
        root_dir=TRAIN_DATASET_ROOT,
        indices=train_indices,
        normalizer=normalizer,
        transform=train_transforms,
    )

    val_dataset = CRCDataset(
        root_dir=TRAIN_DATASET_ROOT,
        indices=val_indices,
        normalizer=normalizer,
        transform=val_transforms,
    )

    # Create data loaders
    print("\n" + "-" * 80)
    print("Creating data loaders...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAINING_CONFIG['batch_size'],
        shuffle=True,
        num_workers=TRAINING_CONFIG['num_workers'],
        pin_memory=TRAINING_CONFIG['pin_memory'],
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=TRAINING_CONFIG['batch_size'],
        shuffle=False,
        num_workers=TRAINING_CONFIG['num_workers'],
        pin_memory=TRAINING_CONFIG['pin_memory'],
    )

    # Create model
    print("\n" + "-" * 80)
    print("Creating model...")
    model = ResNet18Classifier(
        num_classes=TRAINING_CONFIG['num_classes'],
        pretrained=TRAINING_CONFIG['pretrained'],
    )

    # Create trainer
    print("\n" + "-" * 80)
    print("Initializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=TRAINING_CONFIG,
        save_dir=save_dir,
        device=device,
    )

    # Train
    print("\n" + "=" * 80)
    history = trainer.train()

    # Print summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Best validation F1: {history['best_val_metric']:.4f}")
    print(f"Total time: {history['total_time']/3600:.2f} hours")

    # Save configuration
    import yaml
    with open(save_dir / 'config.yaml', 'w') as f:
        yaml.dump({
            'experiment': experiment_config,
            'normalization': {'method': 'vahadane', 'target_image': str(target_image_path)},
            'results': {'best_val_f1': history['best_val_metric'], 'total_time_hours': history['total_time']/3600}
        }, f)

    print("\nVahadane training complete!")
    print("All training experiments finished!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
