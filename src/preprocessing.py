import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional


# Top 5 diseases for classification (most common and clinically relevant)
CLASS_NAMES = [
    'No Finding', 'Infiltration', 'Atelectasis', 'Effusion', 'Consolidation'
]


def infer_class_names(data_dir: str) -> List[str]:
    """Return the class names for the dataset. Always uses Top 5 classes."""
    # Simplified: Always use Top 5 classes
    return CLASS_NAMES


def parse_single_label(finding_labels: str, class_to_index: dict) -> Optional[int]:
    """Map NIH multi-label string to a single class index.
    Picks the first non 'No Finding' label if present, otherwise 'No Finding'.
    Returns None if the label is not in the target classes (will be excluded)."""
    labels = [l.strip() for l in finding_labels.split('|') if l.strip()]
    if not labels:
        return class_to_index.get('No Finding', None)
    
    # First, try to find a disease (excluding 'No Finding')
    for l in labels:
        if l != 'No Finding' and l in class_to_index:
            return class_to_index[l]
    
    # If only 'No Finding' is present
    if 'No Finding' in labels and 'No Finding' in class_to_index:
        return class_to_index['No Finding']
    
    # If no target disease found, return None (exclude this sample)
    return None


class LungXrayDataset(Dataset):
    """Dataset for NIH ChestX-ray classification (Top 5 diseases).

    Expects:
      data_dir/
        train/  val/  test/  (images)
        train_labels.csv  val_labels.csv  test_labels.csv (original NIH columns)
    
    Uses Top 5 most common diseases: No Finding, Infiltration, Atelectasis, Effusion, Consolidation.
    """

    def __init__(self,
                 data_dir: str,
                 split: str,
                 transform: Optional[transforms.Compose] = None,
                 class_names: Optional[List[str]] = None):
        assert split in { 'train', 'val', 'test' }, "split must be 'train'|'val'|'test'"
        self.data_dir = data_dir
        self.split = split
        self.transform = transform or self._get_default_transforms(split)

        # Infer or use provided class names
        if class_names is None:
            self.class_names = infer_class_names(data_dir)
        else:
            self.class_names = class_names
        
        self.class_to_index = {name: idx for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)

        # Load split CSV
        csv_path = os.path.join(self.data_dir, f"{split}_labels.csv")
        df = pd.read_csv(csv_path)

        # Build file list and labels
        image_dir = os.path.join(self.data_dir, split)
        self.images: List[str] = []
        self.labels: List[int] = []
        excluded_count = 0

        for _, row in df.iterrows():
            filename = str(row['Image Index'])
            full_path = os.path.join(image_dir, filename)
            if os.path.isfile(full_path):
                label = parse_single_label(str(row['Finding Labels']), self.class_to_index)
                # Only include samples with target diseases (exclude None)
                if label is not None:
                    self.images.append(full_path)
                    self.labels.append(label)
                else:
                    excluded_count += 1
        
        print(f"[{split}] Loaded {len(self.images)} samples for {self.num_classes} classes: {self.class_names}")
        if excluded_count > 0:
            print(f"[{split}] Excluded {excluded_count} samples (not in target classes)")

    def _get_default_transforms(self, split: str) -> transforms.Compose:
        if split == 'train':
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(20),  # ENHANCED: Increased from 10
                transforms.ColorJitter(brightness=0.2, contrast=0.2),  # ENHANCED: Added contrast
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # NEW: Random translation
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.images[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def get_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test loaders for dataset prepared under data_dir.
    
    Uses Top 5 disease classes.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Infer class names once from the dataset
    class_names = infer_class_names(data_dir)
    print(f"\n{'='*70}")
    print(f"Dataset: {data_dir}")
    print(f"Detected {len(class_names)} classes: {class_names}")
    print(f"{'='*70}\n")

    train_ds = LungXrayDataset(data_dir=data_dir, split='train', class_names=class_names)
    val_ds = LungXrayDataset(data_dir=data_dir, split='val', class_names=class_names)
    test_ds = LungXrayDataset(data_dir=data_dir, split='test', class_names=class_names)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Example usage
    data_dir = "../data"
    train_loader, val_loader, test_loader = get_data_loaders(data_dir)
    
    # Print dataset statistics
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
