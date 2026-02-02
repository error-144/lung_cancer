import torch
import yaml
import argparse
import os
import numpy as np
from model import create_model
from preprocessing import get_data_loaders
from train import Trainer

def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Ensure numeric values are properly typed
    numeric_keys = ['learning_rate', 'weight_decay', 'proto_weight', 'lambda_reg', 'grad_clip']
    for key in numeric_keys:
        if key in config:
            config[key] = float(config[key])
    
    int_keys = ['num_classes', 'num_prototypes', 'batch_size', 'num_epochs', 'resize_size']
    for key in int_keys:
        if key in config:
            config[key] = int(config[key])
    
    return config

def calculate_class_weights(data_loader, num_classes: int, device: str = 'cuda', data_dir: str = 'data_full') -> torch.Tensor:
    """Class weights based on known data distribution (INSTANT + RELIABLE)"""
    print("Setting class weights for imbalanced data...")
    
    # Top 5 distribution with FULL "No Finding" (60,361 samples - no limit!)
    # No Finding: 60,361, Infiltration: 13,183, Atelectasis: 11,545
    # Effusion: 9,264, Consolidation: 3,445
    class_names = ['No Finding', 'Infiltration', 'Atelectasis', 'Effusion', 'Consolidation']
    class_counts = torch.tensor([60361, 13183, 11545, 9264, 3445], dtype=torch.float32)
    
    if num_classes != 5:
        raise ValueError(f"Only 5 classes are supported. Got num_classes={num_classes}")
    
    total = class_counts.sum()
    class_freq = class_counts / total
    
    # Inverse frequency weighting: rare classes get higher weight
    # Use square root to reduce extremes
    class_weights = 1.0 / torch.sqrt(class_freq + 1e-6)
    class_weights = class_weights / class_weights.sum() * num_classes  # Normalize
    
    print("✓ Class weights set!")
    print("  Class weights (higher = rarer):")
    for i, (name, weight, count) in enumerate(zip(class_names, class_weights, class_counts.int())):
        print(f"    {i}. {name:20s}: weight={weight:.2f} (count={int(count):6d})")
    
    return class_weights.to(device)

def main():
    parser = argparse.ArgumentParser(description='Train model with configuration file')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from: {args.config}")
    print(f"Training on {config['num_classes']} classes")
    print(f"Classes: {config.get('class_names', 'Not specified')}")
    
    # Create data loaders
    # Note: num_workers=0 on Windows due to multiprocessing limitations
    train_loader, val_loader, _ = get_data_loaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=0  # Windows doesn't support multiprocess data loading reliably
    )
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # NO CLASS WEIGHTS - Keep it simple!
    print("\n⚠️  Training WITHOUT class weights (simplified mode)")
    class_weights = None
    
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
        weight_decay=config.get('weight_decay', 1e-3),
        num_epochs=config['num_epochs'],
        device=config['device'],
        checkpoint_dir=config['checkpoint_dir'],
        log_dir=config['log_dir'],
        proto_weight=config.get('proto_weight', 0.1),
        lambda_reg=config.get('lambda_reg', 0.1),
        grad_clip=config.get('grad_clip', 1.0),
        class_weights=class_weights
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=config['device'])
        model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.start_epoch = checkpoint['epoch'] + 1
        print(f"Resumed from epoch {checkpoint['epoch']}, continuing from epoch {trainer.start_epoch}")
    
    # Add configuration flags
    trainer.save_base_model = config.get('save_base_model', False)
    trainer.freeze_backbone = config.get('freeze_backbone', False)
    
    # Start training
    print("Starting training...")
    trainer.train()
    
    print("Training completed!")
    print(f"Checkpoints saved in: {config['checkpoint_dir']}")
    print(f"Logs saved in: {config['log_dir']}")

if __name__ == "__main__":
    main()
