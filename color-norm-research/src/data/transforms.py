"""Data augmentation transforms for color normalization research.

IMPORTANT: No color augmentation is applied since color normalization is the
independent variable being studied. Only geometric augmentations are used.
"""

from torchvision import transforms
from config.model_config import IMAGENET_MEAN, IMAGENET_STD, AUGMENTATION_CONFIG


def get_train_transforms():
    """Get training transforms with geometric augmentation.

    Returns:
        torchvision.transforms.Compose: Composed transforms for training

    Note:
        - Geometric augmentation only (flip, rotation)
        - No color augmentation (brightness, contrast, saturation, hue)
        - ImageNet normalization for pretrained ResNet18
    """
    return transforms.Compose([
        transforms.ToPILImage(),  # Convert numpy array to PIL Image

        # Geometric augmentations (preserves color information)
        transforms.RandomHorizontalFlip(p=AUGMENTATION_CONFIG['horizontal_flip_prob']),
        transforms.RandomVerticalFlip(p=AUGMENTATION_CONFIG['vertical_flip_prob']),
        transforms.RandomRotation(degrees=AUGMENTATION_CONFIG['rotation_degrees']),

        # Convert to tensor and normalize
        transforms.ToTensor(),  # Converts to (C, H, W) and scales to [0, 1]
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms():
    """Get validation/test transforms without augmentation.

    Returns:
        torchvision.transforms.Compose: Composed transforms for validation/test

    Note:
        - No augmentation for validation/test
        - Only converts to tensor and normalizes
    """
    return transforms.Compose([
        transforms.ToPILImage(),  # Convert numpy array to PIL Image
        transforms.ToTensor(),  # Converts to (C, H, W) and scales to [0, 1]
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def denormalize_image(tensor):
    """Denormalize an ImageNet-normalized tensor for visualization.

    Args:
        tensor (torch.Tensor): Normalized image tensor of shape (C, H, W) or (B, C, H, W)

    Returns:
        torch.Tensor: Denormalized tensor in [0, 1] range

    Example:
        >>> import torch
        >>> normalized_img = torch.randn(3, 224, 224)
        >>> denormalized_img = denormalize_image(normalized_img)
        >>> # Convert to numpy for visualization
        >>> img_np = denormalized_img.permute(1, 2, 0).numpy()
    """
    import torch

    mean = torch.tensor(IMAGENET_MEAN).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(-1, 1, 1)

    # Handle both (C, H, W) and (B, C, H, W) shapes
    if tensor.dim() == 4:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)

    # Denormalize: x = (x_norm * std) + mean
    denormalized = tensor * std + mean

    # Clamp to [0, 1]
    denormalized = torch.clamp(denormalized, 0, 1)

    return denormalized
