# Training Guide for Top 8 Lung Disease Classification

## Overview
This guide covers the complete training pipeline for prototype-based CNN lung disease classification using the NIH Chest X-ray dataset.

## Training Strategy

### Phase 1: Base Training (Top 8 Diseases)
Train the initial model on the 8 most common diseases:
- No Finding, Infiltration, Atelectasis, Effusion, Mass, Nodule, Pneumothorax, Consolidation

### Phase 2: Fine-tuning Options
Based on results, choose one of:
- **Top 5 Fine-tuning**: If Top 8 performance is poor, reduce to 5 classes
- **BBox Attention**: If Top 8 is good, enhance with spatial attention

## Quick Start

### 1. Base Training (Top 8)
```bash
# Train base model on Top 8 diseases
python src/train_with_config.py --config configs/top8_base.yaml
```

### 2. Fine-tuning Options

#### Option A: Fine-tune to Top 5
```bash
# If Top 8 performance is poor, fine-tune to Top 5
python src/finetune.py --config configs/top5_finetune.yaml --base_model checkpoints_top8/best.pth
```

#### Option B: Fine-tune with BBox Attention
```bash
# If Top 8 is good, enhance with spatial attention
python src/finetune.py --config configs/bbox_attention.yaml --base_model checkpoints_top8/best.pth
```

## Configuration Files

### `configs/top8_base.yaml`
- **Purpose**: Base training on Top 8 diseases
- **Epochs**: 50
- **Classes**: 8 (No Finding, Infiltration, Atelectasis, Effusion, Mass, Nodule, Pneumothorax, Consolidation)
- **Checkpoints**: `checkpoints_top8/`
- **Logs**: `logs_top8/`

### `configs/top5_finetune.yaml`
- **Purpose**: Fine-tune to Top 5 diseases
- **Epochs**: 20
- **Classes**: 5 (No Finding, Infiltration, Atelectasis, Effusion, Mass)
- **Base Model**: `checkpoints_top8/best.pth`
- **Freeze**: Backbone frozen, train only prototypes

### `configs/bbox_attention.yaml`
- **Purpose**: Fine-tune with bbox attention
- **Epochs**: 30
- **Classes**: 8 (same as base)
- **Base Model**: `checkpoints_top8/best.pth`
- **Features**: BBox attention, spatial focus

## Checkpoint Structure

```
checkpoints_top8/
├── latest.pth              # Latest training checkpoint
├── best.pth                # Best validation performance
├── base_model_epoch_10.pth # Base model for fine-tuning
├── base_model_epoch_20.pth # Base model for fine-tuning
└── base_model_epoch_30.pth # Base model for fine-tuning

checkpoints_top5/
├── latest.pth              # Latest fine-tuning checkpoint
└── best.pth                # Best fine-tuned model

checkpoints_bbox/
├── latest.pth              # Latest bbox fine-tuning checkpoint
└── best.pth                # Best bbox attention model
```

## Expected Performance

### Top 8 Base Training
- **Training Accuracy**: 80-90%
- **Validation Accuracy**: 65-75%
- **Test Accuracy**: 60-70%
- **Training Time**: 8-15 hours (GPU)

### Top 5 Fine-tuning
- **Training Accuracy**: 85-95%
- **Validation Accuracy**: 75-85%
- **Test Accuracy**: 70-80%
- **Training Time**: 3-5 hours (GPU)

### BBox Attention Fine-tuning
- **Training Accuracy**: 85-95%
- **Validation Accuracy**: 75-85%
- **Test Accuracy**: 70-80%
- **Training Time**: 4-6 hours (GPU)

## Monitoring Training

### TensorBoard
```bash
# Monitor base training
tensorboard --logdir logs_top8

# Monitor fine-tuning
tensorboard --logdir logs_top5
tensorboard --logdir logs_bbox
```

### Key Metrics to Watch
- **Training Loss**: Should decrease steadily
- **Validation Loss**: Should decrease without overfitting
- **Accuracy**: Should increase and plateau
- **Learning Rate**: Cosine annealing schedule

## Troubleshooting

### Out of Memory (OOM)
- Reduce `batch_size` from 8 to 4 or 2
- Use gradient accumulation
- Reduce image size

### Poor Performance
- Check data loading (ensure correct classes)
- Verify model architecture
- Adjust learning rate
- Increase training epochs

### Overfitting
- Add more data augmentation
- Increase weight decay
- Reduce model complexity
- Early stopping

## File Structure

```
src/
├── train.py                 # Original training script
├── train_with_config.py     # Config-based training
├── finetune.py             # Fine-tuning script
├── model.py                # Model architecture
├── preprocessing.py        # Data loading (Top 8)
└── explain.py              # Model explanation

configs/
├── top8_base.yaml          # Base training config
├── top5_finetune.yaml      # Top 5 fine-tuning config
└── bbox_attention.yaml     # BBox attention config

checkpoints_top8/           # Base model checkpoints
checkpoints_top5/           # Top 5 fine-tuned checkpoints
checkpoints_bbox/           # BBox attention checkpoints

logs_top8/                  # Base training logs
logs_top5/                   # Top 5 fine-tuning logs
logs_bbox/                   # BBox attention logs
```

## Next Steps

1. **Start with base training** on Top 8 diseases
2. **Evaluate performance** after 50 epochs
3. **Choose fine-tuning strategy** based on results:
   - If accuracy < 70%: Fine-tune to Top 5
   - If accuracy >= 70%: Try BBox attention
4. **Compare final models** and select best performing
5. **Deploy best model** for inference

## Tips for Success

- **Monitor training closely** in first few epochs
- **Save base models** every 10 epochs for fine-tuning
- **Use TensorBoard** to visualize training progress
- **Validate on test set** after training
- **Document results** for comparison
