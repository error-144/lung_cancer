# Full Dataset Training Guide

## Current Situation
You're training on `data_subset_balanced` with only **~3,000 images** (300 per class).
Your full dataset has **112,120 images** available! 🎉

---

## Recommended Approach: Balanced Large Dataset

### Step 1: Prepare Full Balanced Dataset (10K samples/class = 80K total)

Run this command to create a large balanced dataset:

```powershell
python src/prepare_full_dataset.py --mode balanced --samples-per-class 10000 --output-dir data_full
```

**What this does:**
- Extracts up to **10,000 samples per class** from your raw data
- Total: ~**80,000 images** (10x more than current!)
- Balanced across all 8 disease categories
- Splits by patient ID to prevent data leakage
- **Time to prepare**: ~10-20 minutes

**Output:**
```
data_full/
├── train/          (~56,000 images, 70%)
├── val/            (~12,000 images, 15%)
├── test/           (~12,000 images, 15%)
├── train_labels.csv
├── val_labels.csv
└── test_labels.csv
```

### Step 2: Train on Full Dataset

```powershell
python src/train_with_config.py --config configs/full_balanced_10k.yaml
```

**Training specs:**
- **Dataset**: ~80,000 images (10K per class)
- **Epochs**: 100
- **Batch size**: 16
- **Expected time**: 1-2 days (depends on GPU)
- **Checkpoints**: Saved to `checkpoints_full/`
- **Logs**: `logs_full/`

### Step 3: Monitor Progress

Open TensorBoard in a separate terminal:
```powershell
tensorboard --logdir logs_full
```
Then open http://localhost:6006 in your browser.

---

## Alternative: Use ALL 100K Images (Unbalanced)

If you want to use the complete dataset:

### Step 1: Prepare Full Unbalanced Dataset

```powershell
python src/prepare_full_dataset.py --mode full --output-dir data_full_complete
```

**Characteristics:**
- Uses ALL 112,120 images
- Highly imbalanced: 60% "No Finding", other classes vary
- **Training time**: 3-5 days
- **Pros**: Maximum data utilization (every single image!)
- **Cons**: Class imbalance may hurt performance on rare diseases

### Step 2: Create config for full training

Create `configs/full_unbalanced.yaml`:
```yaml
data_dir: "data_full_complete"
num_classes: 8
num_prototypes: 10
batch_size: 16
learning_rate: 1e-4
num_epochs: 100
device: "cuda"
checkpoint_dir: "checkpoints_full_unbalanced"
log_dir: "logs_full_unbalanced"
# ... (rest same as full_balanced_10k.yaml)
```

---

## Comparison Table

| Dataset | Training Samples | Balance | Prep Time | Training Time | Recommended |
|---------|-----------------|---------|-----------|---------------|-------------|
| **data_subset_balanced** | ~2,100 | ✅ Perfect | 2 min | 8-15 hrs | ❌ Too small |
| **data_full (10K/class)** | ~56,000 | ✅ Perfect | 15 min | 1-2 days | ✅ **Best** |
| **data_full_complete** | ~78,500 | ❌ Imbalanced | 20 min | 3-5 days | ⚠️ Advanced |

---

## Dataset Size Options

You can customize the samples per class:

```powershell
# Small full dataset (5K per class = 40K total)
python src/prepare_full_dataset.py --mode balanced --samples-per-class 5000 --output-dir data_5k

# Medium (10K per class = 80K total) - RECOMMENDED
python src/prepare_full_dataset.py --mode balanced --samples-per-class 10000 --output-dir data_10k

# Large (15K per class = 120K total - may have duplicates from imbalance)
python src/prepare_full_dataset.py --mode balanced --samples-per-class 15000 --output-dir data_15k
```

---

## Quick Start (Recommended)

### For Immediate Full Training:

```powershell
# 1. Prepare balanced 10K dataset (takes ~15 minutes)
python src/prepare_full_dataset.py --mode balanced --samples-per-class 10000 --output-dir data_full

# 2. Start training (takes 1-2 days)
python src/train_with_config.py --config configs/full_balanced_10k.yaml

# 3. Monitor in TensorBoard (optional, separate terminal)
tensorboard --logdir logs_full
```

---

## Expected Results

With **80K balanced samples**:
- ✅ Better generalization than 3K subset
- ✅ More robust to class variations
- ✅ Improved rare disease detection
- ✅ Better uncertainty estimates
- ✅ Higher validation accuracy expected

**Performance improvements expected:**
- Current (3K): ~60-70% validation accuracy
- Full (80K): ~75-85% validation accuracy (estimated)

---

## Hardware Requirements

### Minimum:
- GPU: NVIDIA GTX 1660 Ti or better
- VRAM: 6GB+ 
- RAM: 16GB
- Storage: 50GB free

### Recommended:
- GPU: RTX 3060/3070 or better
- VRAM: 8GB+
- RAM: 32GB
- Storage: 100GB free

---

## Troubleshooting

### "Out of memory" during data preparation:
- Process runs in batches, but if it fails:
- Use `--samples-per-class 5000` instead of 10000
- Close other applications

### "Out of memory" during training:
- Reduce batch size in config: `batch_size: 8` or `batch_size: 4`
- Reduce image size: `resize_size: 192`

### Training taking too long:
- Start with fewer epochs: `num_epochs: 50`
- Use the best checkpoint to resume later

---

## Next Steps

After full training completes:
1. Evaluate on test set: `python test_ready.py`
2. Fine-tune with bounding box attention: Use `configs/bbox_attention.yaml`
3. Generate explanations: `python src/explain.py`

---

## Questions?

- Want to start small and scale up? Use 5K per class first
- Have powerful GPU? Go straight to 10K per class
- Want maximum data? Use full unbalanced mode

**Recommended for you: Start with 10K balanced dataset! 🚀**

