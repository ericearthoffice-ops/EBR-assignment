"""Select a global target image for color normalization.

This script samples images from all classes, computes their color statistics,
and selects the image closest to the median color profile as the normalization target.

Strategy:
- Sample 100 images per class (900 total)
- Compute 6D color feature vector for each image: (mean_R, mean_G, mean_B, std_R, std_G, std_B)
- Calculate median feature vector across all samples
- Select image with minimum Euclidean distance to median
- Save target image to experiments/macenko/, experiments/reinhard/, experiments/vahadane/

This ensures a single, unbiased target image is used for all normalization methods.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
import shutil

from config.paths import TRAIN_DATASET_ROOT, CLASS_NAMES, EXPERIMENT_ROOT
from config.experiment_config import TARGET_SELECTION_CONFIG


def imread_unicode(path):
    """Read image with Unicode path support using PIL."""
    img = Image.open(path)
    return np.array(img)


def compute_color_features(image):
    """Compute 6D color feature vector for an image.

    Args:
        image (np.ndarray): RGB uint8 image of shape (H, W, 3)

    Returns:
        np.ndarray: Feature vector [mean_R, mean_G, mean_B, std_R, std_G, std_B]
    """
    mean_rgb = image.mean(axis=(0, 1))  # Mean of each channel
    std_rgb = image.std(axis=(0, 1))    # Std of each channel

    features = np.concatenate([mean_rgb, std_rgb])  # 6D vector
    return features


def sample_images_per_class(root_dir, samples_per_class=100, random_seed=42):
    """Sample a fixed number of images from each class.

    Args:
        root_dir (Path): Path to dataset root
        samples_per_class (int): Number of images to sample per class
        random_seed (int): Random seed for reproducibility

    Returns:
        list: List of sampled image paths
    """
    np.random.seed(random_seed)

    sampled_paths = []

    for class_name in CLASS_NAMES:
        class_dir = root_dir / class_name
        all_images = sorted(class_dir.glob('*.tif'))

        if len(all_images) < samples_per_class:
            print(f"[WARNING] Class {class_name} has only {len(all_images)} images, using all")
            sampled = all_images
        else:
            # Random sample without replacement
            indices = np.random.choice(len(all_images), samples_per_class, replace=False)
            sampled = [all_images[i] for i in indices]

        sampled_paths.extend(sampled)

    return sampled_paths


def select_target_image(root_dir, samples_per_class=100, random_seed=42):
    """Select target image closest to median color profile.

    Args:
        root_dir (Path): Path to dataset root
        samples_per_class (int): Number of images to sample per class
        random_seed (int): Random seed for reproducibility

    Returns:
        tuple: (target_image_path, target_features, all_features)
    """
    print("=" * 60)
    print("Selecting Global Target Image for Normalization")
    print("=" * 60)

    # Sample images
    print(f"\nSampling {samples_per_class} images per class...")
    sampled_paths = sample_images_per_class(root_dir, samples_per_class, random_seed)
    print(f"Total sampled images: {len(sampled_paths)}")

    # Compute color features for all samples
    print("\nComputing color features...")
    all_features = []
    all_paths = []

    for i, img_path in enumerate(sampled_paths):
        try:
            img = imread_unicode(img_path)
            features = compute_color_features(img)
            all_features.append(features)
            all_paths.append(img_path)

            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(sampled_paths)} images...")

        except Exception as e:
            print(f"[WARNING] Failed to load {img_path}: {e}")
            continue

    all_features = np.array(all_features)  # Shape: (N, 6)
    print(f"Computed features for {len(all_features)} images")

    # Compute median feature vector
    median_features = np.median(all_features, axis=0)
    print(f"\nMedian color profile:")
    print(f"  Mean RGB: [{median_features[0]:.2f}, {median_features[1]:.2f}, {median_features[2]:.2f}]")
    print(f"  Std RGB: [{median_features[3]:.2f}, {median_features[4]:.2f}, {median_features[5]:.2f}]")

    # Find image closest to median (minimum Euclidean distance)
    distances = np.linalg.norm(all_features - median_features, axis=1)
    min_idx = np.argmin(distances)

    target_path = all_paths[min_idx]
    target_features = all_features[min_idx]
    min_distance = distances[min_idx]

    print(f"\nSelected target image:")
    print(f"  Path: {target_path}")
    print(f"  Mean RGB: [{target_features[0]:.2f}, {target_features[1]:.2f}, {target_features[2]:.2f}]")
    print(f"  Std RGB: [{target_features[3]:.2f}, {target_features[4]:.2f}, {target_features[5]:.2f}]")
    print(f"  Distance to median: {min_distance:.4f}")

    return target_path, target_features, all_features


def save_target_image_to_experiments(source_path):
    """Copy target image to all normalization experiment directories.

    Args:
        source_path (Path): Path to selected target image

    Returns:
        list: Paths where target image was saved
    """
    print("\n" + "=" * 60)
    print("Saving Target Image to Experiment Directories")
    print("=" * 60)

    # Methods that require normalization
    normalization_methods = ['macenko', 'reinhard', 'vahadane']

    saved_paths = []

    for method in normalization_methods:
        dest_dir = EXPERIMENT_ROOT / method
        dest_dir.mkdir(parents=True, exist_ok=True)

        dest_path = dest_dir / 'target_image.tif'

        # Copy target image
        shutil.copy2(source_path, dest_path)
        print(f"[OK] Saved to {dest_path}")

        saved_paths.append(dest_path)

    return saved_paths


def visualize_selection(target_path, all_features, median_features, save_dir=None):
    """Visualize target image selection with color space plots.

    Args:
        target_path (Path): Path to selected target image
        all_features (np.ndarray): All sampled features (N, 6)
        median_features (np.ndarray): Median feature vector (6,)
        save_dir (Path, optional): Directory to save visualization
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec

        # Load target image
        target_img = imread_unicode(target_path)

        # Compute distances to median
        distances = np.linalg.norm(all_features - median_features, axis=1)
        target_idx = np.argmin(distances)

        # Create figure
        fig = plt.figure(figsize=(15, 5))
        gs = GridSpec(1, 3, figure=fig)

        # 1. Target image
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(target_img)
        ax1.set_title('Selected Target Image', fontsize=14, fontweight='bold')
        ax1.axis('off')

        # 2. Mean RGB scatter plot
        ax2 = fig.add_subplot(gs[0, 1], projection='3d')
        ax2.scatter(all_features[:, 0], all_features[:, 1], all_features[:, 2],
                    c='gray', alpha=0.3, s=10, label='Sampled images')
        ax2.scatter(median_features[0], median_features[1], median_features[2],
                    c='red', marker='*', s=200, label='Median', edgecolors='black')
        ax2.scatter(all_features[target_idx, 0], all_features[target_idx, 1], all_features[target_idx, 2],
                    c='blue', marker='o', s=100, label='Selected target', edgecolors='black')
        ax2.set_xlabel('Mean Red')
        ax2.set_ylabel('Mean Green')
        ax2.set_zlabel('Mean Blue')
        ax2.set_title('Mean RGB Color Space', fontsize=12, fontweight='bold')
        ax2.legend()

        # 3. Distance histogram
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(distances, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        ax3.axvline(distances[target_idx], color='blue', linestyle='--', linewidth=2,
                    label=f'Selected (d={distances[target_idx]:.2f})')
        ax3.set_xlabel('Euclidean Distance to Median', fontsize=12)
        ax3.set_ylabel('Frequency', fontsize=12)
        ax3.set_title('Distance Distribution', fontsize=12, fontweight='bold')
        ax3.legend()

        plt.tight_layout()

        # Save if directory provided
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / 'target_selection_visualization.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n[OK] Visualization saved to {save_path}")

        plt.close()

    except ImportError:
        print("\n[INFO] matplotlib not available, skipping visualization")
    except Exception as e:
        print(f"\n[WARNING] Visualization failed: {e}")


def main():
    """Main function to select and save target image."""
    print("\n")
    print("#" * 60)
    print("# Target Image Selection for Color Normalization")
    print("#" * 60)
    print()

    # Check dataset exists
    if not TRAIN_DATASET_ROOT.exists():
        print(f"[ERROR] Training dataset not found at {TRAIN_DATASET_ROOT}")
        return 1

    # Select target image
    target_path, target_features, all_features = select_target_image(
        TRAIN_DATASET_ROOT,
        samples_per_class=TARGET_SELECTION_CONFIG['samples_per_class'],
        random_seed=TARGET_SELECTION_CONFIG['random_seed'],
    )

    # Save to experiment directories
    saved_paths = save_target_image_to_experiments(target_path)

    # Visualize selection
    median_features = np.median(all_features, axis=0)
    visualize_selection(
        target_path,
        all_features,
        median_features,
        save_dir=EXPERIMENT_ROOT / 'target_selection',
    )

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Target image selected: {target_path.name}")
    print(f"Saved to {len(saved_paths)} experiment directories:")
    for path in saved_paths:
        print(f"  - {path}")

    print("\nTarget image is ready for normalization experiments.")
    print("You can now proceed with training scripts.")

    return 0


if __name__ == '__main__':
    sys.exit(main())
