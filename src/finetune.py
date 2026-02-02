import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml
import os
import argparse
from typing import Dict, Optional
import pandas as pd

from model import create_model
from preprocessing import get_data_loaders
from train import Trainer, EvidentialLoss, PrototypeLoss

class FineTuner:
    def __init__(self, 
                 base_model_path: str,
                 config: Dict,
                 device: str = 'cuda'):
        """
        Fine-tune a pre-trained model for different scenarios
        
        Args:
            base_model_path: Path to base model checkpoint
            config: Configuration dictionary
            device: Device to run on
        """
        self.config = config
        self.device = device
        self.base_model_path = base_model_path
        
        # Load base model
        self.model = self._load_base_model()
        
        # Setup fine-tuning parameters
        self._setup_fine_tuning()
        
    def _load_base_model(self):
        """Load base model from checkpoint"""
        print(f"Loading base model from: {self.base_model_path}")
        checkpoint = torch.load(self.base_model_path, map_location=self.device)
        
        # Create model with base configuration
        base_config = checkpoint['config']
        model = create_model(
            num_classes=base_config['num_classes'],
            num_prototypes=base_config['num_prototypes']
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded base model from epoch {checkpoint['epoch']}")
        
        return model
    
    def _setup_fine_tuning(self):
        """Setup fine-tuning parameters"""
        # Freeze backbone if specified
        if self.config.get('freeze_backbone', False):
            for param in self.model.backbone.parameters():
                param.requires_grad = False
            print("✓ Backbone frozen")
        
        # Freeze evidential head if specified
        if self.config.get('freeze_evidential', False):
            for param in self.model.evidential_head.parameters():
                param.requires_grad = False
            print("✓ Evidential head frozen")
        
        # Only train prototypes and evidential head
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable_params:,} / {total_params:,}")
    
    def create_optimizer(self):
        """Create optimizer for fine-tuning"""
        # Only optimize trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        optimizer = optim.AdamW(
            trainable_params,
            lr=self.config['learning_rate'],
            weight_decay=self.config.get('weight_decay', 1e-4)
        )
        
        return optimizer
    
    def create_scheduler(self, optimizer, num_epochs):
        """Create learning rate scheduler"""
        scheduler = optim.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=self.config['learning_rate'] * 0.01
        )
        
        return scheduler
    
    def fine_tune(self, train_loader, val_loader, num_epochs: int):
        """Fine-tune the model"""
        print(f"Starting fine-tuning for {num_epochs} epochs...")
        
        # Create optimizer and scheduler
        optimizer = self.create_optimizer()
        scheduler = self.create_scheduler(optimizer, num_epochs)
        
        # Create loss functions
        evidential_loss = EvidentialLoss(
            num_classes=self.config['num_classes'],
            lambda_reg=self.config.get('lambda_reg', 0.1)
        )
        prototype_loss = PrototypeLoss(
            temperature=1.0
        )
        
        # Setup logging
        log_dir = self.config.get('log_dir', 'logs_finetune')
        writer = SummaryWriter(log_dir)
        
        # Setup checkpointing
        checkpoint_dir = self.config.get('checkpoint_dir', 'checkpoints_finetune')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            # Training
            train_metrics = self._train_epoch(
                train_loader, optimizer, evidential_loss, prototype_loss, epoch
            )
            
            # Validation
            val_metrics = self._validate_epoch(
                val_loader, evidential_loss, prototype_loss, epoch
            )
            
            # Learning rate scheduling
            scheduler.step()
            
            # Logging
            for name, value in {**train_metrics, **val_metrics}.items():
                writer.add_scalar(name, value, epoch)
            
            # Save checkpoint
            self._save_checkpoint(epoch, val_metrics, checkpoint_dir, best_val_loss)
            if val_metrics['val_loss'] < best_val_loss:
                best_val_loss = val_metrics['val_loss']
            
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Val Loss: {val_metrics['val_loss']:.4f}, "
                  f"Val Acc: {val_metrics['val_accuracy']:.2f}%")
        
        writer.close()
        print("Fine-tuning completed!")
    
    def _train_epoch(self, train_loader, optimizer, evidential_loss, prototype_loss, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_evidence_loss = 0
        total_prototype_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Forward pass
            outputs = self.model(data)
            
            # Compute losses
            evidence_loss, _ = evidential_loss(outputs, targets)
            prototype_loss_val, _ = prototype_loss(outputs, targets)
            
            # Total loss
            loss = evidence_loss + self.config.get('proto_weight', 0.1) * prototype_loss_val
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
            optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            total_evidence_loss += evidence_loss.item()
            total_prototype_loss += prototype_loss_val.item()
            
            # Accuracy
            logits = outputs['logits']
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        return {
            'loss': total_loss / len(train_loader),
            'evidence_loss': total_evidence_loss / len(train_loader),
            'prototype_loss': total_prototype_loss / len(train_loader),
            'accuracy': 100.0 * correct / max(total, 1)
        }
    
    def _validate_epoch(self, val_loader, evidential_loss, prototype_loss, epoch):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        total_evidence_loss = 0
        total_prototype_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                
                # Compute losses
                evidence_loss, _ = evidential_loss(outputs, targets)
                prototype_loss_val, _ = prototype_loss(outputs, targets)
                loss = evidence_loss + self.config.get('proto_weight', 0.1) * prototype_loss_val
                
                # Update metrics
                total_loss += loss.item()
                total_evidence_loss += evidence_loss.item()
                total_prototype_loss += prototype_loss_val.item()
                
                # Accuracy
                logits = outputs['logits']
                _, predicted = logits.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return {
            'val_loss': total_loss / len(val_loader),
            'val_evidence_loss': total_evidence_loss / len(val_loader),
            'val_prototype_loss': total_prototype_loss / len(val_loader),
            'val_accuracy': 100.0 * correct / max(total, 1)
        }
    
    def _save_checkpoint(self, epoch, metrics, checkpoint_dir, best_val_loss):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'base_model_path': self.base_model_path,
            'fine_tuned': True
        }
        
        # Save latest
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest.pth'))
        
        # Save best
        if metrics['val_loss'] < best_val_loss:
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best.pth'))
            print(f"✓ New best fine-tuned model saved!")

def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description='Fine-tune pre-trained model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--base_model', type=str, help='Path to base model (overrides config)')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override base model path if provided
    if args.base_model:
        config['base_model_path'] = args.base_model
    
    # Create data loaders
    train_loader, val_loader, _ = get_data_loaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=0
    )
    
    # Create fine-tuner
    fine_tuner = FineTuner(
        base_model_path=config['base_model_path'],
        config=config,
        device=config['device']
    )
    
    # Start fine-tuning
    fine_tuner.fine_tune(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['num_epochs']
    )

if __name__ == "__main__":
    main()
