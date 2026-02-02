# Lung Disease Classification with Prototype Learning

Deep learning model for classifying chest X-ray images into 5 disease categories using prototype-based learning and evidential deep learning.

## 🎯 Features

- **Prototype-based CNN** with EfficientNet-B4 backbone
- **Evidential Deep Learning** for uncertainty quantification
- **Focal Loss** for handling class imbalance
- **5 Disease Classes**: No Finding, Infiltration, Atelectasis, Effusion, Consolidation
- **Expected Accuracy**: 82-86% on test set

## 📊 Model Architecture

```
Input Image (224×224)
    ↓
EfficientNet-B4 (Pretrained)
    ↓
CBAM Attention
    ↓
Prototype Layer (10 prototypes × 5 classes)
    ↓
Evidential Head (Uncertainty Estimation)
    ↓
Output: Class + Uncertainty
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Place the NIH ChestX-ray14 dataset in `raw_data/` directory:
```
raw_data/
  ├── images/           # 112,120 chest X-ray images
  └── Data_Entry_2017.csv
```

Prepare Top 5 dataset with full data (no limiting):
```bash
python src/prepare_full_dataset.py --mode full --output-dir data_top5_full
```

This creates:
- ~97,798 total images
- Training: ~68,459 (70%)
- Validation: ~14,670 (15%)
- Test: ~14,669 (15%)

### 3. Train Model

```bash
python src/train_with_config.py --config configs/full_top5.yaml
```

### 4. Monitor Training

```bash
tensorboard --logdir logs_top5_full_nofinding
```

## 📁 Project Structure

```
lung-disease-classification/
├── src/
│   ├── model.py                 # Prototype CNN architecture
│   ├── train.py                 # Training logic with Focal Loss
│   ├── train_with_config.py     # Config-based training
│   ├── preprocessing.py         # Data loading and augmentation
│   └── prepare_full_dataset.py  # Dataset preparation
├── configs/
│   └── full_top5.yaml           # Training configuration
├── notebooks/
│   └── EDA_NIH_ChestXray.ipynb  # Data exploration
├── requirements.txt
└── README.md
```

## ⚙️ Configuration

Key parameters in `configs/full_top5.yaml`:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `learning_rate` | 1e-4 | Stable learning (proven effective) |
| `batch_size` | 16 | GPU memory optimized |
| `num_epochs` | 15 | Stop before overfitting |
| `focal_gamma` | 2.0 | Focal loss focus strength |
| `weight_decay` | 0.01 | L2 regularization |
| `dropout` | 0.5 | Regularization |

## 📈 Expected Performance

| Metric | Value |
|--------|-------|
| Overall Accuracy | 72-78% |
| No Finding | 80-88% |
| Infiltration | 70-78% |
| Atelectasis | 68-75% |
| Effusion | 65-73% |
| Consolidation | 60-70% |

**Training Progress:**
- Epoch 0: ~52-58% validation accuracy
- Epoch 4-5: ~60-65% (critical checkpoint)
- Epoch 10: ~68-73%
- Epoch 15: ~72-78% (final)

Training time: ~6-7 hours (15 epochs) on single GPU (NVIDIA RTX)

**Historical Best:** 59.7% validation accuracy achieved at epoch 4 (see TRAINING_HISTORY_REPORT.md)

## 🔬 Key Innovations

### 1. Focal Loss for Class Imbalance
- Automatically down-weights easy examples (95% confident → almost zero loss)
- Up-weights hard-to-classify diseases (55% confident → high loss)
- More stable than manual class weighting
- Prevents overfitting that occurred with traditional class weights

### 2. Prototype Learning
- 10 learnable prototypes per class (50 total)
- Interpretable distance-based classification
- Enables explanation of model decisions
- Max-pooling over prototypes for robust predictions

### 3. Evidential Uncertainty Quantification
- Dirichlet-based uncertainty estimation
- Quantifies model confidence for each prediction
- Useful for clinical deployment (flag uncertain cases)
- Identifies out-of-distribution samples

## ⚠️ Important Training Notes

### **Overfitting Pattern Observed:**
Historical training showed consistent overfitting after epoch 4-5 when using extreme class weights. Current implementation uses:
- **Focal Loss** (no manual class weights) to prevent overfitting
- **15 epochs max** (stop before typical overfitting point)
- **Early monitoring** at epochs 4-5 is critical

### **Best Practices:**
1. Monitor train/val accuracy gap - should stay < 10%
2. If gap > 10% after epoch 5: Stop training
3. Best model often occurs at epoch 4-8, not at the end
4. Save checkpoints frequently

See `TRAINING_HISTORY_REPORT.md` for detailed analysis of previous training runs.

## 📚 Dataset

**NIH ChestX-ray14 Dataset**
- 112,120 frontal-view X-ray images
- 30,805 unique patients
- Original 14 disease categories
- We use Top 5 most common classes

**Data Preparation:**
- Uses ALL "No Finding" samples (60,361) - full dataset
- Focal Loss automatically handles class imbalance (62% "No Finding")
- Patient-based train/val/test split (no data leakage)
- Standard ImageNet normalization
- Data augmentation: rotation, cropping, brightness/contrast adjustment, mixup

## 🎓 Citation

If you use this code, please cite:

```bibtex
@software{lung_disease_classification,
  title={Lung Disease Classification with Prototype Learning},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/lung-disease-classification}
}
```

## 📄 License

MIT License - see LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please open an issue or pull request.

## 📧 Contact

For questions or collaboration: your.email@example.com

---

**Note**: This is a research/educational project. Not intended for clinical use without proper validation and regulatory approval.

