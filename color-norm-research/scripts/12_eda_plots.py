"""Exploratory Data Analysis (EDA) script.

This script generates:
1. Class-wise RGB Histograms (checking color distribution)
2. t-SNE comparison of Color Spaces (Original vs Normalized)
3. Representative sample grid (Before/After normalization)

Expected runtime: ~5 minutes
"""

import sys
from pathlib import Path
import random

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm
from sklearn.manifold import TSNE

from config.paths import TRAIN_DATASET_ROOT, RESULTS_ROOT, CLASS_NAMES
from config.experiment_config import EXPERIMENTS
from src.data.dataset import CRCDataset
from src.normalization.normalizer import NormalizerWrapper


def plot_rgb_histogram(dataset, method_name, ax, n_samples=50):
    """Plot RGB histogram for a dataset."""
    # Sample images
    indices = np.random.choice(len(dataset), n_samples, replace=False)
    
    r_vals, g_vals, b_vals = [], [], []
    
    for idx in indices:
        img, _, _ = dataset[idx] # img is (H, W, C) or (C, H, W)?
        # Dataset returns transformed image. 
        # Check if transform is None, then it returns numpy array (H, W, C).
        # We need raw pixels. CRCDataset returns numpy array if no transform.
        
        # Flatten
        r_vals.extend(img[:, :, 0].flatten())
        g_vals.extend(img[:, :, 1].flatten())
        b_vals.extend(img[:, :, 2].flatten())
        
    # Downsample for plotting speed if needed
    if len(r_vals) > 100000:
        step = len(r_vals) // 100000
        r_vals = r_vals[::step]
        g_vals = g_vals[::step]
        b_vals = b_vals[::step]
        
    sns.kdeplot(r_vals, color='red', ax=ax, fill=True, alpha=0.1, label='R')
    sns.kdeplot(g_vals, color='green', ax=ax, fill=True, alpha=0.1, label='G')
    sns.kdeplot(b_vals, color='blue', ax=ax, fill=True, alpha=0.1, label='B')
    
    ax.set_title(f"RGB Distribution - {method_name}")
    ax.set_xlim(0, 255)
    ax.legend()

def plot_color_space_tsne(datasets_dict, save_path, n_pixels_per_method=2000):
    """Plot t-SNE of pixel values to show color space alignment."""
    print("Computing t-SNE of color spaces...")
    
    all_pixels = []
    labels = []
    
    for method_name, dataset in datasets_dict.items():
        # Sample pixels
        pixels = []
        n_images_to_sample = 20
        indices = np.random.choice(len(dataset), n_images_to_sample, replace=False)
        
        for idx in indices:
            img, _, _ = dataset[idx]
            # Take random pixels from this image
            h, w, c = img.shape
            # Flatten
            # img_pixels = img.reshape(-1, 3) 
            # Randomly select subset
            mask = np.random.choice(h*w, n_pixels_per_method // n_images_to_sample, replace=False)
            selected_pixels = img.reshape(-1, 3)[mask]
            pixels.append(selected_pixels)
            
        pixels = np.concatenate(pixels, axis=0)
        all_pixels.append(pixels)
        labels.extend([method_name] * len(pixels))
        
    X = np.concatenate(all_pixels, axis=0) # (N, 3)
    
    # Normalize X for t-SNE? Usually pixels are 0-255. 
    # t-SNE works on distances.
    
    tsne = TSNE(n_components=2, random_state=42, n_iter=1000)
    X_embedded = tsne.fit_transform(X)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.scatterplot(x=X_embedded[:,0], y=X_embedded[:,1], hue=labels, alpha=0.3, s=10, ax=ax)
    ax.set_title("t-SNE of Pixel Color Spaces")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_representative_samples(dataset, save_path, n_samples=5):
    """Plot grid of samples."""
    indices = np.random.choice(len(dataset), n_samples, replace=False)
    
    fig, axes = plt.subplots(1, n_samples, figsize=(n_samples*3, 3))
    if n_samples == 1: axes = [axes]
    
    for ax, idx in zip(axes, indices):
        img, label, _ = dataset[idx]
        class_name = dataset.idx_to_class[label]
        ax.imshow(img)
        ax.set_title(class_name)
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    
def main():
    print("\n" + "=" * 80)
    print("EDA & VISUALIZATION GENARATION")
    print("=" * 80)
    
    output_dir = RESULTS_ROOT / 'eda'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    methods = ['baseline', 'macenko', 'reinhard', 'vahadane']
    datasets = {}
    
    # 1. Setup Datasets for each method
    print("Setting up datasets...")
    for method in methods:
        normalizer = None
        if method != 'baseline':
            target_path = EXPERIMENTS[method]['save_dir'] / 'target_image.tif'
            if target_path.exists():
                normalizer = NormalizerWrapper.from_target_image(
                    method_name=EXPERIMENTS[method]['normalization_method'],
                    target_image_path=target_path,
                )
        
        # Use Validation set for EDA likely, or Train? 
        # PLAN says "Before/After representative images".
        # Let's use TRAIN_DATASET_ROOT but no transforms (raw items).
        datasets[method] = CRCDataset(
            root_dir=TRAIN_DATASET_ROOT,
            normalizer=normalizer,
            transform=None # No pytorch transforms, just normalization
        )

    # 2. Plot RGB Histograms
    print("\nGenerating RGB Histograms...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, method in enumerate(methods):
        plot_rgb_histogram(datasets[method], method, axes[i])
        
    plt.tight_layout()
    hist_path = output_dir / 'rgb_histograms.png'
    plt.savefig(hist_path)
    print(f"Saved: {hist_path}")
    
    # 3. t-SNE of Color Space
    print("\nGenerating t-SNE of Color Spaces...")
    tsne_path = output_dir / 'color_space_tsne.png'
    plot_color_space_tsne(datasets, tsne_path)
    print(f"Saved: {tsne_path}")
    
    # 4. Representative Images Matrix
    # (Original vs Norm methods)
    print("\nGenerating Comparison Matrix...")
    n_images = 5
    # Pick random indices
    indices = np.random.choice(len(datasets['baseline']), n_images, replace=False)
    
    fig, axes = plt.subplots(n_images, len(methods), figsize=(len(methods)*3, n_images*3))
    
    for row_idx, img_idx in enumerate(indices):
        for col_idx, method in enumerate(methods):
            ax = axes[row_idx, col_idx]
            img, label, _ = datasets[method][img_idx]
            ax.imshow(img)
            if row_idx == 0:
                ax.set_title(method.upper())
            if col_idx == 0:
                ax.set_ylabel(datasets['baseline'].idx_to_class[label])
                
            ax.set_xticks([])
            ax.set_yticks([])
            
    plt.tight_layout()
    matrix_path = output_dir / 'normalization_comparison_matrix.png'
    plt.savefig(matrix_path)
    print(f"Saved: {matrix_path}")

    return 0

if __name__ == '__main__':
    # Need to handle potential Tiatoolbox multiprocessing issues if called
    sys.exit(main())
