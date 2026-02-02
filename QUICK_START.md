# 🚀 Quick Start Guide - Training Your Model

## Ready to Train!

Your codebase is fully configured and ready for training. Here's how to start:

---

## Option 1: Quick Test (Recommended First)

**Test that everything works with 1 epoch (~10-15 minutes):**

```bash
python src/train_with_config.py --config configs/quick_test.yaml
```

This will:
- ✅ Verify data loading works
- ✅ Confirm model training runs
- ✅ Check GPU/CUDA setup
- ✅ Test checkpoint saving

**Expected output:**
```
Loading data...
Train samples: 2,104
Validation samples: ~440
Creating model...
Starting training...
Epoch 1/1: [=====>] loss: 2.34, acc: 45.2%
Validation: loss: 2.56, acc: 42.1%
✓ Checkpoint saved!
```

---

## Option 2: Full Training (After Test Passes)

**Start the full 50-epoch training (~8-15 hours):**

```bash
python src/train_with_config.py --config configs/top8_base.yaml
```

**Or double-click:** `START_TRAINING.bat` (Windows GUI)

---

## Option 3: Alternative - Use Original Script

```bash
python src/train.py
```

This uses hardcoded config (Top 8, 50 epochs, batch_size=8).

---

## Monitor Training

### TensorBoard (Real-time Visualization)

Open a **new terminal** and run:

```bash
tensorboard --logdir logs_top8
```

Then open browser: http://localhost:6006

You'll see:
- Loss curves (training + validation)
- Accuracy curves
- Learning rate schedule
- Real-time updates every epoch

### Console Output

Training shows live progress:
```
Epoch 1/50:  [=====>] loss: 2.3456, ev_loss: 1.8234, proto_loss: 5.2340, acc: 45.23%
Validation Results - Epoch 1:
Overall Accuracy: 42.15%
Per-class Accuracies:
  No Finding: 65.2%
  Infiltration: 38.4%
  ...

Epoch 2/50:  [=====>] loss: 2.1234, ev_loss: 1.6543, proto_loss: 4.6901, acc: 52.34%
...
```

---

## What Happens During Training

### Checkpoints Saved:
```
checkpoints_top8/
├── latest.pth              # Every epoch
├── best.pth                # When validation improves
├── base_model_epoch_10.pth # Every 10 epochs
├── base_model_epoch_20.pth
└── ...
```

### Logs Created:
```
logs_top8/
└── events.out.tfevents.*  # TensorBoard logs
```

---

## Expected Performance

### Training Progress:
- **Epochs 1-10**: Loss decreases rapidly, accuracy 40-55%
- **Epochs 11-30**: Steady improvement, accuracy 55-70%
- **Epochs 31-50**: Fine-tuning, accuracy 65-75%

### Final Expected Results:
- **Training Accuracy**: 80-90%
- **Validation Accuracy**: 65-75%
- **Best saved at**: `checkpoints_top8/best.pth`

---

## Troubleshooting

### Out of Memory (OOM):
Edit `configs/top8_base.yaml`:
```yaml
batch_size: 4  # Reduce from 8 to 4
```

### Slow Training:
Check GPU is being used:
```python
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Training Stops:
Resume from checkpoint:
```bash
python src/train_with_config.py --config configs/top8_base.yaml --resume checkpoints_top8/latest.pth
```

---

## After Training Completes

### 1. Evaluate Best Model
```bash
# Load best checkpoint and test
python src/explain.py  # Generate explanations
```

### 2. Check Results
- Best validation accuracy in `checkpoints_top8/best.pth`
- Review TensorBoard logs
- Analyze per-class accuracies

### 3. Next Steps
**If accuracy < 70%:**
```bash
python src/finetune.py --config configs/top5_finetune.yaml
```

**If accuracy >= 70%:**
```bash
python src/finetune.py --config configs/bbox_attention.yaml
```

---

## Quick Commands Reference

```bash
# Quick test (1 epoch)
python src/train_with_config.py --config configs/quick_test.yaml

# Full training (50 epochs)
python src/train_with_config.py --config configs/top8_base.yaml

# Monitor with TensorBoard
tensorboard --logdir logs_top8

# Resume training
python src/train_with_config.py --config configs/top8_base.yaml --resume checkpoints_top8/latest.pth

# Fine-tune to Top 5
python src/finetune.py --config configs/top5_finetune.yaml

# Hardware check
python src/hardware_check.py
```

---

## Training Configuration Summary

**From `configs/top8_base.yaml`:**
- **Model**: Prototype-CNN (EfficientNet-B4 + CBAM + Prototypes + Evidential)
- **Classes**: 8 (Top 8 diseases)
- **Prototypes**: 10 per class (80 total)
- **Batch Size**: 8
- **Learning Rate**: 1e-4 (with cosine annealing)
- **Epochs**: 50
- **Dataset**: 2,104 training samples (Top 8 filtered)
- **GPU**: NVIDIA RTX 4060 (7GB)

---

## Ready? Let's Go! 🚀

**Start with quick test:**
```bash
python src/train_with_config.py --config configs/quick_test.yaml
```

**Then full training:**
```bash
python src/train_with_config.py --config configs/top8_base.yaml
```

Good luck with your training! 🎯



