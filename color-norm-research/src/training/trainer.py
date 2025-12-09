"""Training loop with mixed precision and checkpointing."""

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import time
import numpy as np

from src.training.metrics import compute_metrics


class Trainer:
    """Training loop with mixed precision, early stopping, and checkpointing.

    This trainer handles:
    - Mixed precision training (FP16) for memory efficiency
    - Learning rate scheduling (ReduceLROnPlateau)
    - Early stopping based on validation metric
    - Checkpoint saving (best model only)
    - TensorBoard logging
    - Progress tracking

    Args:
        model (nn.Module): ResNet18 classifier
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        config (dict): Training configuration with keys:
            - learning_rate (float)
            - weight_decay (float)
            - epochs (int)
            - class_weights (list)
            - mixed_precision (bool)
            - scheduler_patience (int)
            - scheduler_factor (float)
            - scheduler_min_lr (float)
            - early_stopping_patience (int)
            - early_stopping_metric (str)
        save_dir (str or Path): Directory to save checkpoints and logs
        device (str): Device to use ('cuda' or 'cpu')

    Examples:
        >>> from src.models.resnet import ResNet18Classifier
        >>> from config.model_config import TRAINING_CONFIG
        >>>
        >>> model = ResNet18Classifier()
        >>> trainer = Trainer(model, train_loader, val_loader, TRAINING_CONFIG, save_dir)
        >>> trainer.train()
        >>> # Training complete, best model saved
    """

    def __init__(self, model, train_loader, val_loader, config, save_dir, device='cuda'):
        """Initialize trainer."""
        self.device = device
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Loss function with class weights
        if config['class_weights'] is not None:
            class_weights = torch.FloatTensor(config['class_weights']).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
        )

        # Learning rate scheduler (ReduceLROnPlateau)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',  # Maximize validation F1
            factor=config['scheduler_factor'],
            patience=config['scheduler_patience'],
            min_lr=config.get('scheduler_min_lr', 1e-7),
            verbose=True,
        )

        # Mixed precision scaler
        self.use_mixed_precision = config['mixed_precision'] and self.device == 'cuda'
        self.scaler = GradScaler() if self.use_mixed_precision else None

        # TensorBoard writer
        log_dir = self.save_dir / 'logs'
        self.writer = SummaryWriter(log_dir=str(log_dir))

        # Training state
        self.current_epoch = 0
        self.best_val_metric = 0.0
        self.patience_counter = 0
        self.early_stopping_patience = config['early_stopping_patience']
        self.early_stopping_metric = config['early_stopping_metric']

        # Training history
        self.train_losses = []
        self.train_accuracies = []
        self.val_metrics_history = []

        print(f"Trainer initialized:")
        print(f"  Device: {self.device}")
        print(f"  Mixed precision: {self.use_mixed_precision}")
        print(f"  Learning rate: {config['learning_rate']}")
        print(f"  Batch size: {config['batch_size']}")
        print(f"  Epochs: {config['epochs']}")
        print(f"  Early stopping patience: {self.early_stopping_patience}")
        print(f"  Save directory: {self.save_dir}")

    def train_epoch(self):
        """Train for one epoch.

        Returns:
            tuple: (avg_loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels, _) in enumerate(self.train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            # Mixed precision forward pass
            if self.use_mixed_precision:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            # Print progress every 100 batches
            if (batch_idx + 1) % 100 == 0:
                batch_acc = 100.0 * predicted.eq(labels).sum().item() / labels.size(0)
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                      f"Loss: {loss.item():.4f}, Acc: {batch_acc:.2f}%")

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100.0 * correct / total

        return avg_loss, accuracy

    @torch.no_grad()
    def validate(self):
        """Validate on validation set.

        Returns:
            dict: Validation metrics
        """
        self.model.eval()
        all_preds = []
        all_labels = []

        for images, labels, _ in self.val_loader:
            images = images.to(self.device)

            if self.use_mixed_precision:
                with autocast():
                    outputs = self.model(images)
            else:
                outputs = self.model(images)

            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

        # Compute metrics
        metrics = compute_metrics(all_labels, all_preds)

        return metrics

    def save_checkpoint(self, epoch, metrics, is_best=False):
        """Save model checkpoint.

        Args:
            epoch (int): Current epoch number
            metrics (dict): Validation metrics
            is_best (bool): Whether this is the best model so far
        """
        checkpoint_dir = self.save_dir / 'checkpoints'
        checkpoint_dir.mkdir(exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'best_val_metric': self.best_val_metric,
        }

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        # Ensure checkpoint directory exists (handle Unicode paths)
        import os
        os.makedirs(checkpoint_dir, exist_ok=True)

        if is_best:
            save_path = checkpoint_dir / 'best.pth'
            # Ensure directory exists before saving
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, str(save_path))
            print(f"  [CHECKPOINT] Saved best model to {save_path}")

        # Also save latest checkpoint
        latest_path = checkpoint_dir / 'latest.pth'
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, str(latest_path))

    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint to resume training.

        Args:
            checkpoint_path (str or Path): Path to checkpoint file
        """
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.best_val_metric = checkpoint['best_val_metric']

        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        print(f"Best validation metric: {self.best_val_metric:.4f}")

    def train(self):
        """Full training loop with early stopping.

        Returns:
            dict: Training history
        """
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)

        start_time = time.time()

        for epoch in range(self.current_epoch + 1, self.config['epochs'] + 1):
            epoch_start = time.time()

            print(f"\nEpoch {epoch}/{self.config['epochs']}")
            print("-" * 80)

            # Train
            train_loss, train_acc = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Print epoch summary
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Acc: {val_metrics['accuracy']*100:.2f}%, Val F1: {val_metrics['macro_f1']:.4f}")
            print(f"  Val Kappa: {val_metrics['cohen_kappa']:.4f}")
            print(f"  Learning Rate: {current_lr:.2e}")

            # Log to TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_metrics['accuracy'] * 100, epoch)
            self.writer.add_scalar('F1/val', val_metrics['macro_f1'], epoch)
            self.writer.add_scalar('Kappa/val', val_metrics['cohen_kappa'], epoch)
            self.writer.add_scalar('LearningRate', current_lr, epoch)

            # Update learning rate scheduler
            metric_to_track = val_metrics[self.early_stopping_metric]
            self.scheduler.step(metric_to_track)

            # Save history
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_metrics_history.append(val_metrics)

            # Check if this is the best model
            if metric_to_track > self.best_val_metric:
                improvement = metric_to_track - self.best_val_metric
                self.best_val_metric = metric_to_track
                self.save_checkpoint(epoch, val_metrics, is_best=True)
                self.patience_counter = 0
                print(f"  [BEST] New best model! {self.early_stopping_metric}: {self.best_val_metric:.4f} (+{improvement:.4f})")
            else:
                self.patience_counter += 1
                print(f"  [INFO] No improvement. Patience: {self.patience_counter}/{self.early_stopping_patience}")

            # Early stopping check
            if self.patience_counter >= self.early_stopping_patience:
                print(f"\n[EARLY STOPPING] No improvement for {self.early_stopping_patience} epochs")
                print(f"Best {self.early_stopping_metric}: {self.best_val_metric:.4f}")
                break

            # Epoch time
            epoch_time = time.time() - epoch_start
            print(f"  Epoch time: {epoch_time/60:.2f} minutes")

            self.current_epoch = epoch

        # Training complete
        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print("TRAINING COMPLETE")
        print("=" * 80)
        print(f"Total training time: {total_time/3600:.2f} hours")
        print(f"Best validation {self.early_stopping_metric}: {self.best_val_metric:.4f}")
        print(f"Best model saved at: {self.save_dir / 'checkpoints' / 'best.pth'}")

        self.writer.close()

        # Return training history
        history = {
            'train_losses': self.train_losses,
            'train_accuracies': self.train_accuracies,
            'val_metrics_history': self.val_metrics_history,
            'best_val_metric': self.best_val_metric,
            'total_time': total_time,
        }

        return history
