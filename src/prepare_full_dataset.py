import os
import shutil
import logging
from pathlib import Path
from typing import Dict, List
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Top 5 diseases for classification (most common and clinically relevant)
DISEASES = [
    'No Finding', 'Infiltration', 'Atelectasis', 'Effusion', 'Consolidation'
]


def parse_primary_label(finding_labels: str) -> str:
    """Extract primary label from multi-label string (Top 5 diseases only)"""
    labels = [l.strip() for l in finding_labels.split('|') if l.strip()]
    if not labels:
        return 'No Finding'
    
    # Return first Top 5 disease (excluding 'No Finding' if possible)
    for l in labels:
        if l != 'No Finding' and l in DISEASES:
            return l
    
    # If only 'No Finding' is present
    if 'No Finding' in labels:
        return 'No Finding'
    
    # If no Top 5 disease found, return None (will be excluded)
    return None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Prepare full or balanced dataset for training')
    parser.add_argument('--mode', type=str, choices=['full', 'balanced'], default='balanced',
                       help='full: use all samples, balanced: limit per class')
    parser.add_argument('--samples-per-class', type=int, default=10000,
                       help='For balanced mode: max samples per class (default: 10000)')
    parser.add_argument('--output-dir', type=str, default='data_full',
                       help='Output directory name (default: data_full)')
    parser.add_argument('--limit-no-finding', type=int, default=None,
                       help='Limit "No Finding" class to this many samples (default: None = no limit)')
    args = parser.parse_args()
    
    # Resolve project root
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    
    # Configuration
    data_root = project_root / 'raw_data'
    output_root = project_root / args.output_dir
    images_dir = data_root / 'images'
    label_csv = data_root / 'Data_Entry_2017.csv'
    
    # Training parameters
    train_ratio = 0.7
    val_ratio = 0.15
    seed = 42
    
    np.random.seed(seed)
    
    logger.info(f"Using Top 5 diseases: {DISEASES}")
    
    # Validation
    if not label_csv.exists():
        raise FileNotFoundError(f"Labels not found: {label_csv}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Loading labels from: {label_csv}")
    
    # Load and process labels
    df = pd.read_csv(label_csv)
    df['primary_label'] = df['Finding Labels'].apply(parse_primary_label)
    
    # Filter out None labels (non-selected diseases)
    df = df[df['primary_label'].notna()]
    
    # Filter to images that exist on disk
    logger.info("Filtering to images present on disk...")
    df['image_path'] = df['Image Index'].apply(lambda x: str(images_dir / x))
    df = df[df['image_path'].apply(lambda p: os.path.isfile(p))]
    logger.info(f"Total usable images: {len(df):,}")
    
    # Print initial class distribution
    logger.info("\nClass distribution in full dataset:")
    for cls in DISEASES:
        count = len(df[df['primary_label'] == cls])
        percentage = (count / len(df)) * 100
        logger.info(f"  {cls:20s}: {count:6,} ({percentage:5.1f}%)")
    
    # Apply "No Finding" limit if specified
    if args.limit_no_finding is not None:
        no_finding_df = df[df['primary_label'] == 'No Finding']
        other_df = df[df['primary_label'] != 'No Finding']
        
        if len(no_finding_df) > args.limit_no_finding:
            logger.info(f"\n⚠️ Limiting 'No Finding' from {len(no_finding_df):,} to {args.limit_no_finding:,} samples")
            no_finding_df = no_finding_df.sample(n=args.limit_no_finding, random_state=seed)
            df = pd.concat([no_finding_df, other_df], axis=0).reset_index(drop=True)
            logger.info(f"New total: {len(df):,} samples")
            
            logger.info("\nClass distribution after limiting 'No Finding':")
            for cls in DISEASES:
                count = len(df[df['primary_label'] == cls])
                percentage = (count / len(df)) * 100
                logger.info(f"  {cls:20s}: {count:6,} ({percentage:5.1f}%)")
    
    # Sample based on mode
    if args.mode == 'balanced':
        logger.info(f"\nCreating balanced subset with {args.samples_per_class:,} samples per class...")
        selected_parts: List[pd.DataFrame] = []
        counts: Dict[str, int] = {}
        
        for cls in DISEASES:
            cls_df = df[df['primary_label'] == cls]
            if len(cls_df) == 0:
                logger.warning(f"Class '{cls}' has 0 samples")
                continue
            take = min(args.samples_per_class, len(cls_df))
            part = cls_df.sample(n=take, random_state=seed)
            selected_parts.append(part)
            counts[cls] = len(part)
        
        subset_df = pd.concat(selected_parts, axis=0).drop_duplicates(
            subset=['Image Index']
        ).reset_index(drop=True)
        
        logger.info("\nBalanced subset class distribution:")
        for cls in DISEASES:
            logger.info(f"  {cls:20s}: {counts.get(cls, 0):6,}")
        logger.info(f"Total selected: {len(subset_df):,}")
    else:
        # Use all samples
        subset_df = df.copy()
        logger.info(f"\nUsing full dataset: {len(subset_df):,} samples")
    
    # Train/val/test split by patient (prevents data leakage)
    logger.info("\nSplitting by patient IDs into train/val/test...")
    patient_ids = subset_df['Patient ID'].unique()
    train_pat, temp_pat = train_test_split(
        patient_ids, train_size=train_ratio, random_state=seed
    )
    val_ratio_adj = val_ratio / (1 - train_ratio)
    val_pat, test_pat = train_test_split(
        temp_pat, train_size=val_ratio_adj, random_state=seed
    )
    
    split_map = {
        'train': set(train_pat),
        'val': set(val_pat),
        'test': set(test_pat)
    }
    
    # Prepare output directories
    for split in ['train', 'val', 'test']:
        ensure_dir(output_root / split)
    
    # Copy images and create CSVs
    logger.info("\nCopying images to output directory...")
    total_copied = 0
    
    for split, pats in split_map.items():
        split_df = subset_df[subset_df['Patient ID'].isin(pats)].copy()
        copied = 0
        
        logger.info(f"\nProcessing {split} split ({len(split_df):,} images)...")
        for i, (_, row) in enumerate(split_df.iterrows()):
            src = Path(row['image_path'])
            dst = output_root / split / row['Image Index']
            
            if not dst.exists():
                shutil.copy2(src, dst)
            copied += 1
            
            # Progress indicator
            if (i + 1) % 1000 == 0:
                logger.info(f"  Copied {i + 1:,} / {len(split_df):,} images...")
        
        split_df.drop(columns=['image_path'], inplace=True)
        split_df.to_csv(output_root / f'{split}_labels.csv', index=False)
        
        logger.info(f"{split} split complete: {len(split_df):,} samples")
        total_copied += copied
    
    logger.info("\n" + "="*70)
    logger.info("Dataset preparation COMPLETE!")
    logger.info("="*70)
    logger.info(f"Output location: {output_root}")
    logger.info(f"Total images: {total_copied:,}")
    logger.info(f"Mode: {args.mode}")
    
    # Print split sizes
    train_size = len(subset_df[subset_df['Patient ID'].isin(train_pat)])
    val_size = len(subset_df[subset_df['Patient ID'].isin(val_pat)])
    test_size = len(subset_df[subset_df['Patient ID'].isin(test_pat)])
    
    logger.info(f"\nSplit sizes:")
    logger.info(f"  Training:   {train_size:6,} samples ({train_size/total_copied*100:5.1f}%)")
    logger.info(f"  Validation: {val_size:6,} samples ({val_size/total_copied*100:5.1f}%)")
    logger.info(f"  Test:       {test_size:6,} samples ({test_size/total_copied*100:5.1f}%)")
    
    logger.info(f"\nUpdate your config file:")
    logger.info(f"  data_dir: \"{args.output_dir}\"")
    logger.info("\nReady for training!")


if __name__ == '__main__':
    main()




