"""
ResNet18 feature extraction: load pretrained model and embed all images.
"""

import os
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet18
from PIL import Image
from tqdm import tqdm

from utils import load_config, setup_logging, load_image_paths, ensure_dir, load_json, save_json


logger = setup_logging()


class ResNet18Extractor:
    """ResNet18 feature extractor (frozen weights)."""
    
    def __init__(self, config: Dict, device: str = None):
        self.config = config
        self.device = device or config['feature_extraction']['device']
        self.device = torch.device(self.device)
        
        # Load pretrained ResNet18
        self.model = resnet18(pretrained=config['feature_extraction']['pretrained'])
        # Remove final classification layer
        self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Loaded ResNet18 on device: {self.device}")
        
        # Preprocessing pipeline (ImageNet normalization)
        self.transform = transforms.Compose([
            transforms.Resize((config['preprocessing']['output_size'], 
                              config['preprocessing']['output_size'])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=config['preprocessing']['normalize_mean'],
                std=config['preprocessing']['normalize_std']
            )
        ])
    
    def extract_embedding(self, image_path: str) -> np.ndarray:
        """
        Extract embedding for a single image.
        Returns (512,) feature vector.
        """
        try:
            image = Image.open(image_path).convert('RGB')
            x = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model(x)
            
            # Flatten from (1, 512, 1, 1) to (512,)
            embedding = embedding.squeeze().cpu().numpy()
            return embedding
        
        except Exception as e:
            logger.warning(f"Failed to extract embedding from {image_path}: {e}")
            return None


def embed_dataset(input_dir: str, output_dir: str, config: Dict) -> None:
    """
    Extract embeddings for all processed images.
    Saves embeddings and metadata.
    """
    ensure_dir(output_dir)
    
    # Initialize extractor
    extractor = ResNet18Extractor(config)
    
    # Load image paths
    image_paths = load_image_paths(input_dir)
    total_images = sum(len(paths) for paths in image_paths.values())
    logger.info(f"Found {total_images} images across {len(image_paths)} IDs")
    
    # Extract embeddings
    embeddings_dict = {}
    metadata_records = []
    
    with tqdm(total=total_images, desc="Extracting embeddings") as pbar:
        for salamander_id, paths in image_paths.items():
            embeddings_dict[salamander_id] = []
            
            for image_path in paths:
                embedding = extractor.extract_embedding(image_path)
                
                if embedding is not None:
                    embeddings_dict[salamander_id].append(embedding)
                    
                    metadata_records.append({
                        'salamander_id': salamander_id,
                        'image_path': image_path,
                        'filename': os.path.basename(image_path),
                        'embedding_id': len(metadata_records)
                    })
                else:
                    logger.warning(f"Skipped {image_path}")
                
                pbar.update(1)
    
    # Save embeddings as NPZ (memory-efficient)
    embeddings_npz = {}
    for salamander_id, emb_list in embeddings_dict.items():
        if emb_list:
            embeddings_npz[salamander_id] = np.array(emb_list)
    
    embeddings_path = os.path.join(output_dir, 'embeddings.npz')
    np.savez_compressed(embeddings_path, **embeddings_npz)
    logger.info(f"Saved embeddings to {embeddings_path}")
    
    # Save metadata
    metadata_df = pd.DataFrame(metadata_records)
    metadata_path = os.path.join(output_dir, 'metadata.csv')
    metadata_df.to_csv(metadata_path, index=False)
    logger.info(f"Saved metadata to {metadata_path}")
    
    # Summary statistics
    logger.info(f"\n=== Embedding Extraction Summary ===")
    logger.info(f"Total images embedded: {len(metadata_records)}")
    logger.info(f"Unique IDs with embeddings: {len(embeddings_dict)}")
    logger.info(f"Images skipped: {total_images - len(metadata_records)}")
    logger.info(f"Embedding dimension: {config['feature_extraction']['embedding_dim']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract ResNet18 embeddings')
    parser.add_argument('--input', type=str, default='data/processed',
                        help='Input directory (default: data/processed)')
    parser.add_argument('--output', type=str, default='data/embeddings',
                        help='Output directory (default: data/embeddings)')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Config file (default: configs/config.yaml)')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    embed_dataset(args.input, args.output, config)
