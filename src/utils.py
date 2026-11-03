"""
Shared utilities for image processing, logging, and data handling.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any

import yaml
import numpy as np
import pandas as pd


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def setup_logging(log_file: str = None, level: str = "INFO") -> logging.Logger:
    """Configure logging."""
    logger = logging.getLogger(__name__)
    logger.setLevel(getattr(logging, level))
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    # File handler (optional)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    
    return logger


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def load_image_paths(root_dir: str) -> Dict[str, List[str]]:
    """
    Load image paths organized by SalamanderID.
    
    Expects structure: root_dir/{SalamanderID}/{image.jpg}
    Returns: {SalamanderID: [path1, path2, ...]}
    """
    image_paths = {}
    for salamander_id in os.listdir(root_dir):
        id_path = os.path.join(root_dir, salamander_id)
        if not os.path.isdir(id_path):
            continue
        
        images = []
        for fname in os.listdir(id_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                images.append(os.path.join(id_path, fname))
        
        if images:
            image_paths[salamander_id] = sorted(images)
    
    return image_paths


def save_image_metadata(image_paths: Dict[str, List[str]], 
                       output_file: str) -> pd.DataFrame:
    """
    Save image paths and metadata to CSV.
    Useful for tracking which images were processed.
    """
    records = []
    for salamander_id, paths in image_paths.items():
        for path in paths:
            records.append({
                'salamander_id': salamander_id,
                'image_path': path,
                'filename': os.path.basename(path)
            })
    
    df = pd.DataFrame(records)
    ensure_dir(os.path.dirname(output_file))
    df.to_csv(output_file, index=False)
    return df


def save_json(data: Any, output_file: str) -> None:
    """Save data to JSON file."""
    ensure_dir(os.path.dirname(output_file))
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(input_file: str) -> Any:
    """Load data from JSON file."""
    with open(input_file, 'r') as f:
        return json.load(f)


def stratified_train_test_split(
    salamander_ids: List[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    """
    Split unique salamander IDs into train/val/test sets.
    Ensures no ID appears in multiple splits.
    """
    np.random.seed(random_seed)
    ids = np.array(salamander_ids)
    np.random.shuffle(ids)
    
    n = len(ids)
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    
    train_ids = ids[:train_size].tolist()
    val_ids = ids[train_size:train_size + val_size].tolist()
    test_ids = ids[train_size + val_size:].tolist()
    
    return train_ids, val_ids, test_ids


def save_splits(
    train_ids: List[str],
    val_ids: List[str],
    test_ids: List[str],
    output_dir: str
) -> None:
    """Save ID splits to JSON files."""
    ensure_dir(output_dir)
    save_json(train_ids, os.path.join(output_dir, 'train_ids.json'))
    save_json(val_ids, os.path.join(output_dir, 'val_ids.json'))
    save_json(test_ids, os.path.join(output_dir, 'test_ids.json'))


def load_splits(splits_dir: str) -> Tuple[List[str], List[str], List[str]]:
    """Load ID splits from JSON files."""
    train_ids = load_json(os.path.join(splits_dir, 'train_ids.json'))
    val_ids = load_json(os.path.join(splits_dir, 'val_ids.json'))
    test_ids = load_json(os.path.join(splits_dir, 'test_ids.json'))
    return train_ids, val_ids, test_ids
