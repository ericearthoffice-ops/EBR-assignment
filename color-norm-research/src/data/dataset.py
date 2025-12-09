"""Dataset class for colorectal cancer tissue patches with on-the-fly normalization."""

from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

from config.paths import CLASS_NAMES, NUM_CLASSES


class CRCDataset(Dataset):
    """Colorectal cancer tissue patch dataset with optional color normalization.

    This dataset loads .tif images from class-organized directories and applies
    optional color normalization on-the-fly during training.

    Args:
        root_dir (str or Path): Path to dataset root (NCT-CRC-HE-100K-NONORM or CRC-VAL-HE-7K)
        indices (list or np.ndarray, optional): Subset of indices to use (for train/val split)
        normalizer (NormalizerWrapper, optional): Color normalizer to apply
        transform (callable, optional): PyTorch transforms for augmentation and normalization

    Attributes:
        image_paths (np.ndarray): Array of Path objects pointing to images
        labels (np.ndarray): Array of integer labels (0-8 for 9 classes)
        class_to_idx (dict): Mapping from class name to label index
        idx_to_class (dict): Mapping from label index to class name

    Examples:
        >>> from config.paths import TRAIN_DATASET_ROOT
        >>> # Create dataset without normalization
        >>> dataset = CRCDataset(TRAIN_DATASET_ROOT)
        >>> image, label, path = dataset[0]
        >>> print(f"Image shape: {image.shape}, Label: {label}")

        >>> # Create dataset with Macenko normalization
        >>> from src.normalization.normalizer import NormalizerWrapper
        >>> normalizer = NormalizerWrapper.from_target_image('macenko', 'target.tif')
        >>> dataset = CRCDataset(TRAIN_DATASET_ROOT, normalizer=normalizer)
    """

    def __init__(
        self,
        root_dir,
        indices=None,
        normalizer=None,
        transform=None,
    ):
        """Initialize CRCDataset."""
        self.root_dir = Path(root_dir)
        self.normalizer = normalizer
        self.transform = transform

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        # Create class-to-index mapping
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(CLASS_NAMES)}
        self.idx_to_class = {idx: class_name for class_name, idx in self.class_to_idx.items()}

        # Load all image paths and labels
        self._load_image_paths()

        # Apply subset indices if provided (for train/val split)
        if indices is not None:
            indices = np.array(indices)
            if indices.max() >= len(self.image_paths):
                raise ValueError(f"Index {indices.max()} out of range for dataset of size {len(self.image_paths)}")
            self.image_paths = self.image_paths[indices]
            self.labels = self.labels[indices]

    def _load_image_paths(self):
        """Load all image paths and corresponding labels from class directories."""
        all_paths = []
        all_labels = []

        for class_name in CLASS_NAMES:
            class_dir = self.root_dir / class_name

            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Class directory not found: {class_dir}. "
                    f"Expected directory structure: {self.root_dir}/{{CLASS_NAME}}/*.tif"
                )

            # Get all .tif files in class directory
            tif_files = sorted(class_dir.glob('*.tif'))

            if len(tif_files) == 0:
                raise ValueError(f"No .tif files found in {class_dir}")

            # Add paths and labels
            all_paths.extend(tif_files)
            class_idx = self.class_to_idx[class_name]
            all_labels.extend([class_idx] * len(tif_files))

        self.image_paths = np.array(all_paths)
        self.labels = np.array(all_labels, dtype=np.int64)

    def __len__(self):
        """Return the number of images in the dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Get an image, label, and path at the given index.

        Args:
            idx (int): Index of the sample

        Returns:
            tuple: (image, label, path) where:
                - image: Tensor of shape (3, 224, 224) after transforms
                - label: int (0-8)
                - path: str (path to the image file)
        """
        # Load image with Unicode path support
        img_path = self.image_paths[idx]
        img = Image.open(img_path)
        img = np.array(img)  # Convert to numpy array (224, 224, 3) uint8

        # Apply color normalization if provided (before transforms)
        if self.normalizer is not None:
            img = self.normalizer.transform(img)

        # Apply PyTorch transforms (augmentation + normalization)
        if self.transform is not None:
            img = self.transform(img)

        label = self.labels[idx]

        return img, label, str(img_path)

    def get_class_distribution(self):
        """Get the distribution of classes in the current dataset.

        Returns:
            dict: Mapping from class name to count
        """
        unique, counts = np.unique(self.labels, return_counts=True)
        distribution = {}

        for class_idx, count in zip(unique, counts):
            class_name = self.idx_to_class[class_idx]
            distribution[class_name] = int(count)

        return distribution

    def get_class_weights(self):
        """Compute balanced class weights for loss function.

        Returns:
            np.ndarray: Array of weights of shape (NUM_CLASSES,)
        """
        unique, counts = np.unique(self.labels, return_counts=True)

        # Initialize weights array
        weights = np.zeros(NUM_CLASSES, dtype=np.float32)

        # Compute inverse frequency weights
        total = len(self.labels)
        for class_idx, count in zip(unique, counts):
            weights[class_idx] = total / (NUM_CLASSES * count)

        return weights


def create_train_val_split(dataset, val_split=0.2, random_seed=42):
    """Create stratified train/validation split indices.

    Args:
        dataset (CRCDataset): Full dataset to split
        val_split (float): Fraction of data to use for validation (default: 0.2)
        random_seed (int): Random seed for reproducibility

    Returns:
        tuple: (train_indices, val_indices) as numpy arrays

    Example:
        >>> from config.paths import TRAIN_DATASET_ROOT
        >>> full_dataset = CRCDataset(TRAIN_DATASET_ROOT)
        >>> train_idx, val_idx = create_train_val_split(full_dataset, val_split=0.2)
        >>> train_dataset = CRCDataset(TRAIN_DATASET_ROOT, indices=train_idx, transform=train_transforms)
        >>> val_dataset = CRCDataset(TRAIN_DATASET_ROOT, indices=val_idx, transform=val_transforms)
    """
    from sklearn.model_selection import train_test_split

    # Get all indices
    indices = np.arange(len(dataset))

    # Stratified split to preserve class distribution
    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_split,
        stratify=dataset.labels,
        random_state=random_seed,
    )

    return train_indices, val_indices
