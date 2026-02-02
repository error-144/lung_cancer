# Module Documentation & Testing Guide

Complete reference for all modules in the lung disease classification system.

---

## 📁 Module Overview

```
src/
├── model.py                    # Model architecture
├── train.py                    # Training logic and loss functions
├── train_with_config.py        # Config-based training launcher
├── preprocessing.py            # Data loading and augmentation
├── prepare_full_dataset.py     # Dataset preparation script
├── explain.py                  # Model interpretation/explainability
├── finetune.py                 # Fine-tuning utilities
└── hardware_check.py           # GPU/system verification
```

---

## 🏗️ Core Modules

### 1. `model.py` - Model Architecture

**Purpose:** Defines the complete model architecture with prototype learning and evidential uncertainty.

#### **Classes:**

##### `ChannelAttention(nn.Module)`
```python
ChannelAttention(in_channels, reduction_ratio=16)
```
- **Purpose:** Channel-wise attention mechanism
- **Input:** Feature maps (batch, channels, height, width)
- **Output:** Attention weights (batch, channels, 1, 1)
- **How it works:** 
  - Global average pooling + global max pooling
  - FC layers to learn channel importance
  - Sigmoid activation for weights

##### `SpatialAttention(nn.Module)`
```python
SpatialAttention(kernel_size=7)
```
- **Purpose:** Spatial attention mechanism
- **Input:** Feature maps (batch, channels, height, width)
- **Output:** Attention weights (batch, 1, height, width)
- **How it works:**
  - Average + max pooling across channels
  - Conv layer to learn spatial importance
  - Sigmoid activation for weights

##### `CBAM(nn.Module)`
```python
CBAM(in_channels, reduction_ratio=16, kernel_size=7)
```
- **Purpose:** Combined Channel and Spatial Attention
- **Input:** Feature maps (batch, 1792, 7, 7) from EfficientNet-B4
- **Output:** Attended features (same shape)
- **How it works:** Channel attention → Spatial attention

##### `PrototypeLearningLayer(nn.Module)`
```python
PrototypeLearningLayer(feature_dim=1792, num_prototypes=10, num_classes=5)
```
- **Purpose:** Learns prototypical representations for each class
- **Parameters:**
  - `prototypes`: (5, 10, 1792) - 10 prototypes per class
  - `class_assignments`: (5, 10) - prototype-to-class mapping
- **Input:** Features (batch, 1792)
- **Output:** 
  - Class logits (batch, 5)
  - Prototype similarities (batch, 5, 10)
- **How it works:**
  1. Compute L2 distance between features and all prototypes
  2. Convert to similarities (negative distance)
  3. Max-pool over 10 prototypes per class → class logits

##### `EvidentialHead(nn.Module)`
```python
EvidentialHead(feature_dim=1792, num_classes=5)
```
- **Purpose:** Estimates uncertainty using Evidential Deep Learning
- **Architecture:**
  - Linear(1792 → 896) → ReLU → Dropout(0.5) → Linear(896 → 5)
- **Input:** Features (batch, 1792)
- **Output:** Dictionary with:
  - `evidence`: (batch, 5) - evidence for each class
  - `alpha`: (batch, 5) - Dirichlet parameters (evidence + 1)
  - `probability`: (batch, 5) - predicted probabilities
  - `uncertainty`: (batch,) - total uncertainty
- **How it works:**
  1. Predict evidence using neural network
  2. Softplus activation (ensures positive)
  3. Compute Dirichlet parameters: α = evidence + 1
  4. Derive probabilities and uncertainty

##### `LungDiseaseModel(nn.Module)`
```python
LungDiseaseModel(num_classes=5, num_prototypes=10, pretrained=True, freeze_backbone=False)
```
- **Purpose:** Main model combining all components
- **Components:**
  - EfficientNet-B4 backbone (1792 features)
  - CBAM attention module
  - Feature reduction layer
  - Prototype learning layer
  - Evidential head
- **Input:** Images (batch, 3, 224, 224)
- **Output:** Dictionary containing:
  - `logits`: (batch, 5) - class predictions
  - `prototype_similarities`: (batch, 5, 10)
  - `evidence`, `alpha`, `probability`, `uncertainty`
  - `attended_features`: (batch, 1792, 7, 7)

#### **Factory Function:**

```python
create_model(num_classes=5, num_prototypes=10, pretrained=True)
```
- **Purpose:** Creates and returns a LungDiseaseModel instance
- **Parameters:**
  - `num_classes`: Number of disease classes (default: 5)
  - `num_prototypes`: Prototypes per class (default: 10)
  - `pretrained`: Use ImageNet weights (default: True)

---

### 2. `train.py` - Training Logic

**Purpose:** Training loops, loss functions, and trainer class.

#### **Classes:**

##### `FocalLoss(nn.Module)`
```python
FocalLoss(gamma=2.0, alpha=None, reduction='mean')
```
- **Purpose:** Focal loss for handling class imbalance
- **Parameters:**
  - `gamma`: Focusing parameter (2.0 = standard)
  - `alpha`: Optional class weights
  - `reduction`: 'mean', 'sum', or 'none'
- **Formula:** 
  ```
  FL(p) = -(1-p)^γ * log(p)
  ```
- **Effect:**
  - Easy examples (p=0.95): Loss reduced by ~50x
  - Hard examples (p=0.55): Loss reduced by ~5x

##### `EvidentialLoss(nn.Module)`
```python
EvidentialLoss(num_classes=5, lambda_reg=0.01, class_weights=None)
```
- **Purpose:** Loss function for evidential deep learning
- **Components:**
  - KL divergence between predicted and target Dirichlet distributions
  - Regularization term to penalize high evidence on wrong predictions
- **Formula:**
  ```
  L = KL(target || predicted) + λ * Σ(evidence)
  ```

##### `PrototypeLoss(nn.Module)`
```python
PrototypeLoss(gamma=2.0, alpha=None)
```
- **Purpose:** Wrapper for Focal Loss on prototype logits
- **Uses:** FocalLoss internally

##### `Trainer`
```python
Trainer(model, train_loader, val_loader, num_classes, 
        learning_rate=1e-4, weight_decay=0.01, num_epochs=15,
        device='cuda', checkpoint_dir='checkpoints', log_dir='logs',
        proto_weight=0.1, lambda_reg=0.01, grad_clip=1.0,
        class_weights=None)
```
- **Purpose:** Handles complete training pipeline
- **Methods:**
  - `train_epoch(epoch)`: Train for one epoch, returns metrics
  - `validate(epoch)`: Validate model, returns metrics
  - `save_checkpoint(epoch, metrics)`: Save model checkpoint
  - `train()`: Main training loop
- **Optimizer:** AdamW with Cosine Annealing LR scheduler
- **Loss:** `total_loss = evidential_loss + proto_weight * focal_loss`

---

### 3. `preprocessing.py` - Data Pipeline

**Purpose:** Data loading, augmentation, and dataset creation.

#### **Constants:**

```python
CLASS_NAMES = ['No Finding', 'Infiltration', 'Atelectasis', 
               'Effusion', 'Consolidation']
```

#### **Functions:**

##### `infer_class_names(data_dir)`
- **Purpose:** Returns class names for the dataset
- **Returns:** List of 5 class names
- **Currently:** Always returns Top 5 classes

##### `parse_single_label(finding_labels, class_to_index)`
- **Purpose:** Convert multi-label string to single class index
- **Logic:**
  1. Split by '|' delimiter
  2. Find first non-"No Finding" Top 5 disease
  3. If none found, return "No Finding" if present
  4. Return None if no Top 5 disease found
- **Example:**
  ```python
  "Infiltration|Mass|Nodule" → 1 (Infiltration - first Top 5)
  "Mass|Nodule" → None (no Top 5 diseases)
  "No Finding" → 0
  ```

#### **Classes:**

##### `LungXrayDataset(Dataset)`
```python
LungXrayDataset(data_dir, split='train', transform=None, class_names=None)
```
- **Purpose:** PyTorch Dataset for lung X-rays
- **Parameters:**
  - `data_dir`: Root directory (e.g., "data_top5_full")
  - `split`: 'train', 'val', or 'test'
  - `transform`: Optional transforms (auto-created if None)
  - `class_names`: Optional class list
- **Attributes:**
  - `images`: List of image paths
  - `labels`: List of class indices (0-4)
  - `class_names`: List of class names
  - `num_classes`: 5
- **Returns:** `(image_tensor, label)` where:
  - `image_tensor`: (3, 224, 224) normalized
  - `label`: Integer 0-4

**Data Augmentation (Training):**
- Resize to 224×224
- Random horizontal flip
- Random rotation (±20°)
- Color jitter (brightness ±0.2, contrast ±0.2)
- Random affine (translation ±10%)
- ImageNet normalization

**Data Augmentation (Val/Test):**
- Resize to 224×224
- ImageNet normalization only

##### `get_data_loaders(data_dir, batch_size=32, num_workers=4, seed=42)`
- **Purpose:** Create train/val/test DataLoaders
- **Returns:** Tuple of (train_loader, val_loader, test_loader)
- **Features:**
  - Auto-detects class names
  - Sets random seeds for reproducibility
  - Pin memory for GPU transfer
  - Shuffle training data only

---

### 4. `prepare_full_dataset.py` - Dataset Preparation

**Purpose:** Prepare dataset from raw NIH ChestX-ray14 data.

#### **Constants:**

```python
DISEASES = ['No Finding', 'Infiltration', 'Atelectasis', 
            'Effusion', 'Consolidation']
```

#### **Functions:**

##### `parse_primary_label(finding_labels)`
- **Purpose:** Extract primary label from multi-label string
- **Returns:** Primary disease name or None

##### `ensure_dir(path)`
- **Purpose:** Create directory if it doesn't exist

##### `main()`
- **Arguments:**
  - `--mode`: 'full' or 'balanced'
  - `--samples-per-class`: Max samples per class (balanced mode)
  - `--output-dir`: Output directory name
  - `--limit-no-finding`: Optional limit for "No Finding" class
  
- **Process:**
  1. Load Data_Entry_2017.csv
  2. Parse primary labels
  3. Filter to Top 5 classes
  4. Apply "No Finding" limit if specified
  5. Split by patient ID (70/15/15)
  6. Copy images to output directories
  7. Create train/val/test CSV files

**Output Structure:**
```
data_top5_full/
├── train/
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── val/
│   └── ...
├── test/
│   └── ...
├── train_labels.csv
├── val_labels.csv
└── test_labels.csv
```

---

### 5. `train_with_config.py` - Config-Based Training

**Purpose:** Launch training using YAML configuration files.

#### **Functions:**

##### `load_config(config_path)`
- **Purpose:** Load and parse YAML configuration
- **Returns:** Dictionary with typed parameters
- **Type conversions:**
  - Float: learning_rate, weight_decay, proto_weight, lambda_reg, grad_clip
  - Int: num_classes, num_prototypes, batch_size, num_epochs, resize_size

##### `calculate_class_weights(data_loader, num_classes, device, data_dir)`
- **Purpose:** Calculate class weights for imbalanced data
- **Method:** Square root of inverse frequency
- **Returns:** Tensor of weights (5,)
- **Note:** Currently NOT USED (class_weights=None in training)

##### `main()`
- **Arguments:**
  - `--config`: Path to YAML config file (required)
  - `--resume`: Path to checkpoint to resume from (optional)
  
- **Process:**
  1. Load configuration from YAML
  2. Create data loaders
  3. Calculate class weights (not used currently)
  4. Create model
  5. Create trainer
  6. Resume from checkpoint if specified
  7. Start training

---

### 6. `explain.py` - Model Interpretation

**Purpose:** Generate explanations for model predictions using prototype similarity and attention maps.

#### **Classes:**

##### `ModelExplainer`
- **Purpose:** Create visual explanations for predictions
- **Methods:**
  - `explain_prediction(image_path)`: Generate explanation for single image
  - `visualize_prototypes()`: Visualize learned prototypes
  - `generate_attention_maps()`: Create attention heatmaps

**Features:**
- Prototype similarity visualization
- Attention map overlays
- Uncertainty quantification display
- Most similar training examples retrieval

---

### 7. `finetune.py` - Fine-tuning Utilities

**Purpose:** Fine-tune pre-trained models on specific subsets or new data.

#### **Classes:**

##### `FineTuner`
- **Purpose:** Handles fine-tuning of base models
- **Features:**
  - Load pre-trained model
  - Freeze/unfreeze specific layers
  - Fine-tune on new data
  - Transfer learning support

---

### 8. `hardware_check.py` - System Validation

**Purpose:** Check GPU availability and system resources.

**Outputs:**
- CUDA availability
- GPU device name
- GPU memory (total/allocated/free)
- PyTorch version
- CUDA version

---

## 🧪 Testing Guide

### **1. Unit Testing - Individual Components**

#### **Test Model Creation:**
```python
# Test in Python/IPython
from src.model import create_model
import torch

# Create model
model = create_model(num_classes=5, num_prototypes=10)

# Test forward pass
x = torch.randn(2, 3, 224, 224)  # Batch of 2 images
outputs = model(x)

# Verify outputs
print("Output keys:", outputs.keys())
print("Logits shape:", outputs['logits'].shape)  # Should be (2, 5)
print("Evidence shape:", outputs['evidence'].shape)  # Should be (2, 5)
print("Alpha shape:", outputs['alpha'].shape)  # Should be (2, 5)

# Expected output shapes:
assert outputs['logits'].shape == (2, 5)
assert outputs['evidence'].shape == (2, 5)
assert outputs['alpha'].shape == (2, 5)
assert outputs['probability'].shape == (2, 5)
assert outputs['uncertainty'].shape == (2,)

print("✅ Model test passed!")
```

#### **Test Data Loading:**
```python
from src.preprocessing import get_data_loaders

# Create data loaders (requires prepared dataset)
train_loader, val_loader, test_loader = get_data_loaders(
    data_dir='data_top5_full',
    batch_size=16,
    num_workers=0
)

# Test batch loading
images, labels = next(iter(train_loader))

print(f"Batch images shape: {images.shape}")  # Should be (16, 3, 224, 224)
print(f"Batch labels shape: {labels.shape}")  # Should be (16,)
print(f"Label range: {labels.min()}-{labels.max()}")  # Should be 0-4
print(f"Train samples: {len(train_loader.dataset)}")
print(f"Val samples: {len(val_loader.dataset)}")
print(f"Test samples: {len(test_loader.dataset)}")

# Verify labels are in valid range
assert labels.min() >= 0
assert labels.max() <= 4

print("✅ Data loading test passed!")
```

#### **Test Loss Functions:**
```python
from src.train import FocalLoss, EvidentialLoss
import torch

# Create dummy data
batch_size = 16
num_classes = 5
logits = torch.randn(batch_size, num_classes)
targets = torch.randint(0, num_classes, (batch_size,))

# Test Focal Loss
focal_loss = FocalLoss(gamma=2.0)
loss = focal_loss(logits, targets)
print(f"Focal loss: {loss.item():.4f}")
assert not torch.isnan(loss), "Focal loss is NaN!"
assert loss.item() > 0, "Focal loss should be positive!"

# Test Evidential Loss
outputs = {
    'evidence': torch.rand(batch_size, num_classes),
    'alpha': torch.rand(batch_size, num_classes) + 1
}
evid_loss = EvidentialLoss(num_classes=num_classes, lambda_reg=0.01)
loss, components = evid_loss(outputs, targets)
print(f"Evidential loss: {loss.item():.4f}")
assert not torch.isnan(loss), "Evidential loss is NaN!"

print("✅ Loss function tests passed!")
```

---

### **2. Integration Testing - Complete Pipeline**

#### **Test Training Setup:**
```python
# Create test_training.py
import torch
from src.model import create_model
from src.preprocessing import get_data_loaders
from src.train import Trainer

# Minimal config
config = {
    'data_dir': 'data_top5_full',
    'num_classes': 5,
    'num_prototypes': 10,
    'batch_size': 4,  # Small batch for testing
    'learning_rate': 1e-4,
    'num_epochs': 2,  # Just 2 epochs
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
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
    checkpoint_dir='test_checkpoints',
    log_dir='test_logs'
)

# Train for 2 epochs (should complete in ~1 hour)
print("Starting integration test (2 epochs)...")
trainer.train()
print("✅ Integration test passed!")
```

Run: `python test_training.py`

---

### **3. Data Validation Testing**

#### **Test Dataset Preparation:**
```bash
# Prepare small test dataset
python src/prepare_full_dataset.py --mode balanced --samples-per-class 1000 --output-dir data_test
```

**Expected output:**
```
INFO:root:Using Top 5 diseases: ['No Finding', 'Infiltration', 'Atelectasis', 'Effusion', 'Consolidation']
...
INFO:root:Total selected: 5,000
INFO:root:  Training:   3,500 samples
INFO:root:  Validation:   750 samples
INFO:root:  Test:         750 samples
```

**Validation checks:**
```python
import pandas as pd

# Check CSV files
train_df = pd.read_csv('data_test/train_labels.csv')
val_df = pd.read_csv('data_test/val_labels.csv')
test_df = pd.read_csv('data_test/test_labels.csv')

print("Train samples:", len(train_df))
print("Val samples:", len(val_df))
print("Test samples:", len(test_df))

# Check class distribution
print("\nTrain class distribution:")
print(train_df['primary_label'].value_counts())

# Verify no patient overlap
train_patients = set(train_df['Patient ID'])
val_patients = set(val_df['Patient ID'])
test_patients = set(test_df['Patient ID'])

assert len(train_patients & val_patients) == 0, "Patient overlap between train/val!"
assert len(train_patients & test_patients) == 0, "Patient overlap between train/test!"
assert len(val_patients & test_patients) == 0, "Patient overlap between val/test!"

print("✅ No patient leakage detected!")
```

---

### **4. GPU/Hardware Testing**

```bash
python src/hardware_check.py
```

**Expected output:**
```
CUDA Available: True
GPU Device: NVIDIA GeForce RTX 3090
GPU Memory: 24.0 GB
PyTorch Version: 2.x.x
CUDA Version: 11.8
```

---

### **5. Checkpoint Testing**

#### **Test Checkpoint Loading:**
```python
import torch
from src.model import create_model

# Load checkpoint
checkpoint = torch.load('checkpoints_top5_full_nofinding/best.pth')

print("Checkpoint keys:", checkpoint.keys())
print("Epoch:", checkpoint['epoch'])
print("Metrics:", checkpoint['metrics'])
print("Config:", checkpoint['config'])

# Create model and load state
model = create_model(num_classes=5, num_prototypes=10)
model.load_state_dict(checkpoint['model_state_dict'])

print("✅ Checkpoint loaded successfully!")

# Test inference
model.eval()
with torch.no_grad():
    x = torch.randn(1, 3, 224, 224)
    outputs = model(x)
    pred = outputs['logits'].argmax(dim=1)
    print(f"Prediction: {pred.item()} ({CLASS_NAMES[pred.item()]})")
```

---

### **6. Config Validation Testing**

#### **Test Config Loading:**
```python
from src.train_with_config import load_config

config = load_config('configs/full_top5.yaml')

print("Configuration loaded:")
for key, value in config.items():
    print(f"  {key}: {value} (type: {type(value).__name__})")

# Verify types
assert isinstance(config['learning_rate'], float)
assert isinstance(config['num_classes'], int)
assert isinstance(config['batch_size'], int)

print("✅ Config validation passed!")
```

---

## 🧪 Automated Test Suite

### **Create Comprehensive Test Script:**

```python
# tests/test_all.py
import pytest
import torch
from src.model import create_model
from src.preprocessing import get_data_loaders, parse_single_label
from src.train import FocalLoss, EvidentialLoss

class TestModel:
    def test_model_creation(self):
        model = create_model(num_classes=5, num_prototypes=10)
        assert model is not None
        
    def test_forward_pass(self):
        model = create_model(num_classes=5)
        x = torch.randn(2, 3, 224, 224)
        outputs = model(x)
        assert outputs['logits'].shape == (2, 5)
        assert outputs['evidence'].shape == (2, 5)

class TestPreprocessing:
    def test_label_parsing(self):
        class_to_index = {'No Finding': 0, 'Infiltration': 1}
        
        assert parse_single_label("No Finding", class_to_index) == 0
        assert parse_single_label("Infiltration", class_to_index) == 1
        assert parse_single_label("Mass|Nodule", class_to_index) is None

class TestLosses:
    def test_focal_loss(self):
        focal = FocalLoss(gamma=2.0)
        logits = torch.randn(16, 5)
        targets = torch.randint(0, 5, (16,))
        loss = focal(logits, targets)
        assert not torch.isnan(loss)
        assert loss.item() > 0
        
    def test_evidential_loss(self):
        evid = EvidentialLoss(num_classes=5)
        outputs = {
            'evidence': torch.rand(16, 5),
            'alpha': torch.rand(16, 5) + 1
        }
        targets = torch.randint(0, 5, (16,))
        loss, _ = evid(outputs, targets)
        assert not torch.isnan(loss)

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
```

**Run:** `python tests/test_all.py`

---

## 🎯 Pre-Training Checklist

Before starting training, verify:

```bash
# 1. Check hardware
python src/hardware_check.py

# 2. Verify dataset exists
ls data_top5_full/train/ | wc -l  # Should show ~68K files

# 3. Test config loading
python -c "from src.train_with_config import load_config; print(load_config('configs/full_top5.yaml'))"

# 4. Test model creation
python -c "from src.model import create_model; m=create_model(5,10); print('Model created:', m)"

# 5. Test single batch
python -c "from src.preprocessing import get_data_loaders; dl,_,_=get_data_loaders('data_top5_full',4,0); x,y=next(iter(dl)); print('Batch:', x.shape, y.shape)"
```

**All tests should pass before starting full training!**

---

## 🐛 Common Issues & Testing

### **Issue: "CUDA out of memory"**
**Test:** Reduce batch size progressively
```yaml
batch_size: 16 → 8 → 4
```

### **Issue: "Index out of bounds"**
**Test:** Verify labels are 0-4
```python
from src.preprocessing import get_data_loaders
dl,_,_ = get_data_loaders('data_top5_full', 16, 0)
for _, labels in dl:
    assert labels.min() >= 0
    assert labels.max() <= 4
    break
print("✅ Labels in valid range")
```

### **Issue: "NaN loss"**
**Test:** Check for invalid data or too-high learning rate
```python
# Reduce learning rate
learning_rate: 1e-4 → 1e-5
```

### **Issue: "Model not learning"**
**Test:** Check if data is loaded correctly
```python
from src.preprocessing import LungXrayDataset
ds = LungXrayDataset('data_top5_full', 'train')
print(f"Dataset size: {len(ds)}")
print(f"Classes: {ds.class_names}")
print(f"Num classes: {ds.num_classes}")

# Check first sample
img, label = ds[0]
print(f"Image shape: {img.shape}")  # (3, 224, 224)
print(f"Label: {label} ({ds.class_names[label]})")
```

---

## 📊 Performance Testing

### **Quick Training Test (30 minutes):**
```bash
# Create tiny test config
cp configs/full_top5.yaml configs/quick_test.yaml

# Edit quick_test.yaml:
# - num_epochs: 3
# - batch_size: 8
# - data_dir: data_test (1000 samples per class)

# Run test training
python src/train_with_config.py --config configs/quick_test.yaml
```

**Expected results in 30 mins:**
- Should complete 3 epochs
- Accuracy should increase
- No crashes
- Checkpoints saved

---

## 🔍 Validation Testing

### **After Training Completes:**

```python
# Evaluate on test set
from src.model import create_model
from src.preprocessing import get_data_loaders
import torch

# Load best model
model = create_model(num_classes=5, num_prototypes=10)
checkpoint = torch.load('checkpoints_top5_full_nofinding/best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
model = model.cuda()

# Load test data
_, _, test_loader = get_data_loaders('data_top5_full', batch_size=32, num_workers=0)

# Evaluate
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.cuda(), labels.cuda()
        outputs = model(images)
        _, predicted = outputs['logits'].max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

accuracy = 100.0 * correct / total
print(f"Test Accuracy: {accuracy:.2f}%")
```

---

## 📝 Testing Checklist

Before deployment:

- [ ] Unit tests pass for all modules
- [ ] Model forward pass works
- [ ] Data loading works correctly
- [ ] Loss functions compute without NaN
- [ ] Training completes for 2-3 epochs without errors
- [ ] Checkpoints can be loaded
- [ ] Validation accuracy improves over epochs
- [ ] Test set evaluation works
- [ ] GPU memory usage is acceptable
- [ ] No patient data leakage between splits

---

## 🎯 Quick Validation Commands

```bash
# Test 1: Hardware
python src/hardware_check.py

# Test 2: Data preparation (small)
python src/prepare_full_dataset.py --mode balanced --samples-per-class 100 --output-dir data_tiny

# Test 3: Model creation
python -c "from src.model import create_model; create_model(5); print('OK')"

# Test 4: Config loading
python -c "from src.train_with_config import load_config; load_config('configs/full_top5.yaml'); print('OK')"

# Test 5: Quick training (2 epochs on tiny data)
python src/train_with_config.py --config configs/quick_test.yaml
```

All should complete without errors!

---

## 📚 Module Dependencies

```
model.py
  └── torch, timm, torch.nn

train.py
  └── torch, model.py, preprocessing.py, tensorboard

train_with_config.py
  └── torch, yaml, model.py, train.py, preprocessing.py

preprocessing.py
  └── torch, PIL, pandas, torchvision.transforms

prepare_full_dataset.py
  └── pandas, numpy, shutil, pathlib, sklearn

explain.py
  └── model.py, preprocessing.py, matplotlib, torch

finetune.py
  └── model.py, preprocessing.py, train.py, yaml
```

---

## 🔧 Debugging Tools

### **1. Enable CUDA Debug Mode:**
```bash
set CUDA_LAUNCH_BLOCKING=1
python src/train_with_config.py --config configs/full_top5.yaml
```

### **2. Check Model Parameters:**
```python
model = create_model(5, 10)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
```

### **3. Profile Memory Usage:**
```python
import torch
torch.cuda.empty_cache()
print(f"Allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print(f"Reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB")
```

---

## 📖 Documentation Files

- **README.md** - Main project documentation
- **ARCHITECTURE_REVIEW.md** - Detailed architecture validation
- **TRAINING_HISTORY_REPORT.md** - Analysis of all training runs
- **TRAINING_PARAMETERS_REVIEW.md** - Parameter explanations
- **MODULE_DOCUMENTATION.md** - This file

---

**Last Updated:** November 4, 2025  
**Version:** 1.0 with Focal Loss Implementation

