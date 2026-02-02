import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Tuple, Optional
import os
from tqdm import tqdm
import numpy as np
import pandas as pd

from model import create_model
from preprocessing import get_data_loaders

class EvidentialLoss(nn.Module):
    def __init__(self, num_classes: int, lambda_reg: float = 0.1, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_reg = lambda_reg
        self.class_weights = class_weights  # NEW: Class weights for imbalance
        
    def forward(self, 
                outputs: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute evidential loss with uncertainty regularization
        
        Args:
            outputs: Dictionary containing model outputs
            targets: Ground truth labels
            
        Returns:
            tuple: (total_loss, loss_components)
        """
        evidence = outputs['evidence']
        alpha = outputs['alpha']
        
        # One-hot encode targets
        target_oh = F.one_hot(targets, num_classes=self.num_classes).float()
        
        # Compute KL divergence between predicted Dirichlet and target distribution
        S = torch.sum(alpha, dim=1, keepdim=True)
        A = torch.sum(target_oh * (torch.digamma(S) - torch.digamma(alpha)), dim=1)
        
        # Compute regularization term
        reg = self.lambda_reg * torch.sum(evidence, dim=1)
        
        # Total loss
        loss = A + reg
        
        # NEW: Apply class weights if available
        if self.class_weights is not None:
            class_weights_expanded = self.class_weights[targets]  # Get weights for each sample
            loss = loss * class_weights_expanded
        
        return loss.mean(), {
            'kl_div': A.mean(),
            'reg': reg.mean()
        }

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None, reduction: str = 'mean'):
        """
        Focal Loss for handling class imbalance.
        
        Args:
            gamma: Focusing parameter (higher = more focus on hard examples). Default: 2.0
            alpha: Optional class weights. Default: None (equal weights)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Model predictions (batch_size, num_classes) - raw logits
            targets: Ground truth labels (batch_size,)
        
        Returns:
            Focal loss value
        """
        # Compute cross entropy loss first
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        # Get probabilities
        p = torch.exp(-ce_loss)  # probability of correct class
        
        # Compute focal weight: (1 - p)^gamma
        focal_weight = (1 - p) ** self.gamma
        
        # Apply focal weight
        focal_loss = focal_weight * ce_loss
        
        # Apply alpha (class weights) if provided
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class PrototypeLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        """Prototype loss using Focal Loss for better class balance."""
        super().__init__()
        self.focal_loss = FocalLoss(gamma=gamma, alpha=alpha)

    def forward(self,
                outputs: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits = outputs['logits']
        focal = self.focal_loss(logits, targets)
        return focal, {'focal': focal}

class Trainer:
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 num_classes: int,
                 learning_rate: float = 1e-4,
                 weight_decay: float = 1e-3,
                 num_epochs: int = 100,
                 device: str = 'cuda',
                 checkpoint_dir: str = 'checkpoints',
                 log_dir: str = 'logs',
                 proto_weight: float = 0.1,
                 lambda_reg: float = 0.1,
                 grad_clip: float = 1.0,
                 class_weights: Optional[torch.Tensor] = None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.device = device
        self.num_epochs = num_epochs
        self.proto_weight = proto_weight
        self.lambda_reg = lambda_reg
        self.grad_clip = grad_clip
        self.class_weights = class_weights
        
        # Create optimizers with configurable weight_decay
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs
        )
        
        # Create loss functions WITH lambda_reg and Focal Loss
        self.evidential_loss = EvidentialLoss(num_classes=num_classes, lambda_reg=lambda_reg, class_weights=class_weights)
        # Use Focal Loss (gamma=2.0) for prototype loss - handles imbalance better
        self.prototype_loss = PrototypeLoss(gamma=2.0, alpha=class_weights)
        
        # Setup logging and checkpointing
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.checkpoint_dir = checkpoint_dir
        self.writer = SummaryWriter(log_dir)
        
        # Initialize best metrics
        self.best_val_loss = float('inf')
        
        # For resuming training
        self.start_epoch = 0
        
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_evidence_loss = 0
        total_prototype_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_idx, (data, targets) in enumerate(pbar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Forward pass
            outputs = self.model(data)
            
            # Compute losses
            evidence_loss, evidence_components = self.evidential_loss(outputs, targets)
            prototype_loss, prototype_components = self.prototype_loss(outputs, targets)
            
            # Total loss with prototype weighting for stability
            loss = evidence_loss + self.proto_weight * prototype_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip is not None and self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            total_evidence_loss += evidence_loss.item()
            total_prototype_loss += prototype_loss.item()
            # Accuracy from logits
            logits = outputs['logits']
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'ev_loss': f'{evidence_loss.item():.4f}',
                'proto_loss': f'{prototype_loss.item():.4f}',
                'acc': f'{(100.0 * correct / max(total, 1)):.2f}%'
            })
        
        # Update learning rate
        self.scheduler.step()
        
        # Compute average losses
        avg_loss = total_loss / len(self.train_loader)
        avg_evidence_loss = total_evidence_loss / len(self.train_loader)
        avg_prototype_loss = total_prototype_loss / len(self.train_loader)
        accuracy = 100.0 * correct / max(total, 1)
        
        return {
            'loss': avg_loss,
            'evidence_loss': avg_evidence_loss,
            'prototype_loss': avg_prototype_loss,
            'accuracy': accuracy
        }
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        total_evidence_loss = 0
        total_prototype_loss = 0
        correct = 0
        total = 0
        
        for data, targets in tqdm(self.val_loader, desc='Validation'):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Forward pass
            outputs = self.model(data)
            
            # Compute losses
            evidence_loss, _ = self.evidential_loss(outputs, targets)
            prototype_loss, _ = self.prototype_loss(outputs, targets)
            loss = evidence_loss + self.proto_weight * prototype_loss
            
            # Update metrics
            total_loss += loss.item()
            total_evidence_loss += evidence_loss.item()
            total_prototype_loss += prototype_loss.item()
            # Accuracy from logits
            logits = outputs['logits']
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        # Compute average losses
        avg_loss = total_loss / len(self.val_loader)
        avg_evidence_loss = total_evidence_loss / len(self.val_loader)
        avg_prototype_loss = total_prototype_loss / len(self.val_loader)
        accuracy = 100.0 * correct / max(total, 1)
        
        return {
            'val_loss': avg_loss,
            'val_evidence_loss': avg_evidence_loss,
            'val_prototype_loss': avg_prototype_loss,
            'val_accuracy': accuracy
        }
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Save model checkpoint with enhanced metadata"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': {
                'num_classes': self.num_classes,
                'num_prototypes': 10,  # Default from model
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'dataset': 'top5_diseases',
                'model_type': 'prototype_cnn',
                'timestamp': pd.Timestamp.now().isoformat()
            }
        }
        
        # Save latest checkpoint
        torch.save(
            checkpoint,
            os.path.join(self.checkpoint_dir, 'latest.pth')
        )
        
        # Save best checkpoint
        if metrics['val_loss'] < self.best_val_loss:
            self.best_val_loss = metrics['val_loss']
            torch.save(
                checkpoint,
                os.path.join(self.checkpoint_dir, 'best.pth')
            )
            print(f"✓ New best model saved! Val Loss: {metrics['val_loss']:.4f}")
        
        # Save base model for fine-tuning (every 10 epochs)
        if hasattr(self, 'save_base_model') and self.save_base_model and epoch % 10 == 0:
            base_checkpoint = checkpoint.copy()
            base_checkpoint['config']['base_model'] = True
            torch.save(
                base_checkpoint,
                os.path.join(self.checkpoint_dir, f'base_model_epoch_{epoch}.pth')
            )
            print(f"✓ Base model saved for fine-tuning at epoch {epoch}")
    
    def train(self):
        """Main training loop"""
        for epoch in range(self.start_epoch, self.num_epochs):
            # Train for one epoch
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Combine metrics
            metrics = {**train_metrics, **val_metrics}
            
            # Log metrics
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, epoch)
            
            # Save checkpoint
            self.save_checkpoint(epoch, metrics)
            
            # Print metrics
            print(f"\nEpoch {epoch} metrics:")
            for name, value in metrics.items():
                print(f"{name}: {value:.4f}")
            print()
            
            # Track best model
            current_val_loss = metrics.get('val_loss', float('inf'))
            if current_val_loss < self.best_val_loss:
                self.best_val_loss = current_val_loss
                print(f"✓ Validation improved! Loss: {current_val_loss:.4f}")
        
        print(f"\n{'='*70}")
        print("Training completed!")
        print(f"Best model saved with val_loss: {self.best_val_loss:.4f}")
        print(f"{'='*70}")

def main():
    # Configuration for Top 5 diseases
    config = {
        'data_dir': 'data_top5',
        'num_classes': 5,       # Top 5 diseases
        'num_prototypes': 10,
        'batch_size': 8,        # use 8 if OOM
        'learning_rate': 1e-4,
        'num_epochs': 50,       # More epochs for better convergence
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'checkpoint_dir': 'checkpoints_top8',
        'log_dir': 'logs_top8',
        'save_base_model': True  # Save base model for fine-tuning
    }
    
    # Create data loaders
    train_loader, val_loader, _ = get_data_loaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=0
    )
    
    # Create model
    model = create_model(
        num_classes=config['num_classes'],
        num_prototypes=config['num_prototypes']
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=config['num_classes'],
        learning_rate=config['learning_rate'],
        num_epochs=config['num_epochs'],
        device=config['device'],
        checkpoint_dir=config['checkpoint_dir'],
        log_dir=config['log_dir']
    )
    
    # Add base model saving flag
    trainer.save_base_model = config.get('save_base_model', False)
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
