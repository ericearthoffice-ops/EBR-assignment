"""Wrapper for TIAToolbox stain normalizers with caching and convenience methods."""

import numpy as np
import logging
from pathlib import Path
from tiatoolbox.tools.stainnorm import get_normalizer
from tiatoolbox.utils import imread

# Setup logging for normalization errors
logger = logging.getLogger(__name__)


class NormalizerWrapper:
    """Wrapper for TIAToolbox stain normalizers with caching.

    This wrapper provides a consistent interface for all TIAToolbox normalizers
    and caches the fitted normalizer state for efficient on-the-fly normalization.

    Supported methods:
        - 'macenko': Macenko stain normalization (eigenvector-based)
        - 'reinhard': Reinhard color normalization (LAB color space)
        - 'vahadane': Vahadane stain normalization (dictionary learning)

    Args:
        method_name (str): Name of normalization method

    Attributes:
        method_name (str): Name of the normalization method
        normalizer (StainNormalizer): TIAToolbox normalizer instance
        _is_fitted (bool): Whether normalizer has been fitted to target image

    Examples:
        >>> # Method 1: Create and fit manually
        >>> normalizer = NormalizerWrapper('macenko')
        >>> target_img = imread('target.tif', as_uint8=True)
        >>> normalizer.fit(target_img)
        >>> normalized_img = normalizer.transform(source_img)

        >>> # Method 2: Create from target image path (recommended)
        >>> normalizer = NormalizerWrapper.from_target_image('macenko', 'target.tif')
        >>> normalized_img = normalizer.transform(source_img)
    """

    SUPPORTED_METHODS = ['macenko', 'reinhard', 'vahadane']

    def __init__(self, method_name):
        """Initialize normalizer wrapper.

        Args:
            method_name (str): Name of normalization method ('macenko', 'reinhard', or 'vahadane')

        Raises:
            ValueError: If method_name is not supported
        """
        if method_name not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported normalization method: {method_name}. "
                f"Supported methods: {self.SUPPORTED_METHODS}"
            )

        self.method_name = method_name
        self.normalizer = get_normalizer(method_name)
        self._is_fitted = False

    def fit(self, target_image):
        """Fit normalizer to target image.

        Args:
            target_image (np.ndarray): RGB uint8 image of shape (H, W, 3)

        Raises:
            ValueError: If target_image has invalid shape or dtype
        """
        # Validate input
        if not isinstance(target_image, np.ndarray):
            raise TypeError(f"target_image must be numpy array, got {type(target_image)}")

        if target_image.dtype != np.uint8:
            raise ValueError(f"target_image must be uint8, got {target_image.dtype}")

        if target_image.ndim != 3 or target_image.shape[2] != 3:
            raise ValueError(
                f"target_image must be RGB (H, W, 3), got shape {target_image.shape}"
            )

        # Fit normalizer
        self.normalizer.fit(target_image)
        self._is_fitted = True

    def transform(self, image):
        """Apply normalization to image.

        Args:
            image (np.ndarray): RGB uint8 image of shape (H, W, 3)

        Returns:
            np.ndarray: Normalized RGB uint8 image of shape (H, W, 3)

        Raises:
            RuntimeError: If normalizer has not been fitted
            ValueError: If image has invalid shape or dtype
        """
        if not self._is_fitted:
            raise RuntimeError(
                f"Normalizer must be fitted before transform. "
                f"Call fit() first or use from_target_image() class method."
            )

        # Validate input
        if not isinstance(image, np.ndarray):
            raise TypeError(f"image must be numpy array, got {type(image)}")

        if image.dtype != np.uint8:
            raise ValueError(f"image must be uint8, got {image.dtype}")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"image must be RGB (H, W, 3), got shape {image.shape}")

        # Apply normalization with error handling for Vahadane stability
        try:
            normalized = self.normalizer.transform(image)

            # Ensure output is uint8 (should be, but safety check)
            if normalized.dtype != np.uint8:
                normalized = np.clip(normalized, 0, 255).astype(np.uint8)

            return normalized

        except (np.linalg.LinAlgError, ValueError, RuntimeError) as e:
            # Vahadane can fail on low-contrast or problematic images
            # Fall back to returning original image (identity transform)
            logger.warning(
                f"Normalization failed for {self.method_name}: {type(e).__name__}: {e}. "
                f"Returning original image (identity transform)."
            )
            return image.copy()

    def fit_transform(self, target_image, source_image):
        """Fit normalizer to target and transform source in one step.

        Args:
            target_image (np.ndarray): RGB uint8 target image (H, W, 3)
            source_image (np.ndarray): RGB uint8 source image (H, W, 3)

        Returns:
            np.ndarray: Normalized source image (H, W, 3)
        """
        self.fit(target_image)
        return self.transform(source_image)

    @property
    def is_fitted(self):
        """Check if normalizer has been fitted.

        Returns:
            bool: True if fitted, False otherwise
        """
        return self._is_fitted

    @classmethod
    def from_target_image(cls, method_name, target_image_path):
        """Create normalizer fitted to target image from path.

        This is the recommended way to create a normalizer for use with CRCDataset.

        Args:
            method_name (str): Name of normalization method
            target_image_path (str or Path): Path to target image file

        Returns:
            NormalizerWrapper: Fitted normalizer ready to use

        Raises:
            FileNotFoundError: If target image file does not exist

        Example:
            >>> normalizer = NormalizerWrapper.from_target_image('macenko', 'experiments/macenko/target_image.png')
            >>> dataset = CRCDataset(root_dir, normalizer=normalizer)
        """
        target_image_path = Path(target_image_path)

        if not target_image_path.exists():
            raise FileNotFoundError(f"Target image not found: {target_image_path}")

        # Load target image
        target_image = imread(str(target_image_path), as_uint8=True)

        # Create and fit normalizer
        wrapper = cls(method_name)
        wrapper.fit(target_image)

        return wrapper

    def save_target_image(self, save_path):
        """Save the fitted target image for reproducibility.

        Note: This only works if the normalizer's internal target image is accessible.
        For most normalizers, you should save the original target image separately.

        Args:
            save_path (str or Path): Path to save target image
        """
        raise NotImplementedError(
            "Target image saving not implemented. "
            "Save the original target image used for fitting instead."
        )

    def __repr__(self):
        """String representation of normalizer."""
        fitted_status = "fitted" if self._is_fitted else "not fitted"
        return f"NormalizerWrapper(method='{self.method_name}', status='{fitted_status}')"
