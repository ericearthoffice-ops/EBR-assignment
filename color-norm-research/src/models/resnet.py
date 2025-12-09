"""ResNet18 classifier for colorectal cancer tissue classification."""

import torch
import torch.nn as nn
from torchvision import models

from config.paths import NUM_CLASSES


class ResNet18Classifier(nn.Module):
    """ResNet18-based classifier for 9-class tissue classification.

    This model uses a pretrained ResNet18 from ImageNet and replaces the final
    fully connected layer for 9-class output.

    Args:
        num_classes (int): Number of output classes (default: 9)
        pretrained (bool): Use ImageNet pretrained weights (default: True)
        freeze_backbone (bool): Freeze early layers (default: False)

    Attributes:
        backbone (nn.Module): ResNet18 feature extractor
        fc (nn.Linear): Final classification layer

    Examples:
        >>> model = ResNet18Classifier(num_classes=9, pretrained=True)
        >>> x = torch.randn(32, 3, 224, 224)  # Batch of 32 images
        >>> output = model(x)  # Shape: (32, 9)
    """

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=False):
        """Initialize ResNet18 classifier."""
        super(ResNet18Classifier, self).__init__()

        self.num_classes = num_classes
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone

        # Load pretrained ResNet18
        if pretrained:
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.backbone = models.resnet18(weights=None)

        # Get number of features from the original fc layer
        num_features = self.backbone.fc.in_features

        # Replace the final fc layer for 9-class output
        self.backbone.fc = nn.Linear(num_features, num_classes)

        # Optionally freeze backbone layers
        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all layers except the final fc layer."""
        # Freeze all parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze only the final fc layer
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self):
        """Unfreeze all layers for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.freeze_backbone = False

    def forward(self, x):
        """Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (B, 3, 224, 224)

        Returns:
            torch.Tensor: Logits of shape (B, num_classes)
        """
        return self.backbone(x)

    def get_num_parameters(self, trainable_only=False):
        """Get the number of parameters in the model.

        Args:
            trainable_only (bool): Count only trainable parameters

        Returns:
            int: Number of parameters
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.parameters())

    def save(self, path):
        """Save model state dict.

        Args:
            path (str): Path to save the model
        """
        torch.save({
            'state_dict': self.state_dict(),
            'num_classes': self.num_classes,
            'pretrained': self.pretrained,
            'freeze_backbone': self.freeze_backbone,
        }, path)

    @classmethod
    def load(cls, path, device='cpu'):
        """Load model from saved state dict.

        Args:
            path (str): Path to saved model
            device (str): Device to load model onto

        Returns:
            ResNet18Classifier: Loaded model
        """
        checkpoint = torch.load(path, map_location=device)

        model = cls(
            num_classes=checkpoint['num_classes'],
            pretrained=False,  # Don't reload ImageNet weights
            freeze_backbone=checkpoint['freeze_backbone'],
        )

        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)

        return model


def create_resnet18_classifier(config):
    """Factory function to create ResNet18 classifier from config.

    Args:
        config (dict): Configuration dictionary with keys:
            - num_classes (int)
            - pretrained (bool)
            - freeze_backbone (bool, optional)

    Returns:
        ResNet18Classifier: Initialized model
    """
    model = ResNet18Classifier(
        num_classes=config.get('num_classes', NUM_CLASSES),
        pretrained=config.get('pretrained', True),
        freeze_backbone=config.get('freeze_backbone', False),
    )

    return model


if __name__ == '__main__':
    # Test the model
    print("Testing ResNet18Classifier...")

    model = ResNet18Classifier(num_classes=9, pretrained=True)
    print(f"Total parameters: {model.get_num_parameters():,}")
    print(f"Trainable parameters: {model.get_num_parameters(trainable_only=True):,}")

    # Test forward pass
    x = torch.randn(4, 3, 224, 224)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output logits range: [{output.min().item():.2f}, {output.max().item():.2f}]")

    print("\nModel architecture:")
    print(model)
