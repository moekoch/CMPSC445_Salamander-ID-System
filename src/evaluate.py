"""
Evaluation: rank-1 accuracy, mAP, and threshold analysis on held-out IDs.
"""

import os
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from tqdm import tqdm

from feature_extractor import ResNet18Extractor
from utils import load_config, setup_logging, load_splits, stratified_train_test_split, save_splits


logger = setup_logging()


def compute_rank1_accuracy(
    embeddings_dict: Dict[str, np.ndarray],
    test_ids: List[str]
) -> float:
    """
    For each test ID, check if the most similar ID in the gallery is the correct one.
    Returns rank-1 retrieval accuracy.
    """
    correct = 0
    total = 0
    
    for test_id in test_ids:
        test_embeddings = embeddings_dict[test_id]
        
        # For each image of this test ID
        for test_embedding in test_embeddings:
            # Compute similarity to all gallery IDs (excluding this test ID)
            similarities = {}
            for gallery_id, gallery_embeddings in embeddings_dict.items():
                if gallery_id == test_id:
                    continue
                
                # Average similarity to all images of this gallery ID
                distances = [cosine(test_embedding, emb) for emb in gallery_embeddings]
                similarity = 1 - np.mean(distances)
                similarities[gallery_id] = similarity
            
            # Check if the most similar ID is correct
            best_id = max(similarities, key=similarities.get)
            if best_id == test_id:
                correct += 1
            
            total += 1
    
    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def compute_map(
    embeddings_dict: Dict[str, np.ndarray],
    test_ids: List[str],
    relevance_threshold: float = 0.85
) -> float:
    """
    Compute mean average precision (mAP) on test IDs.
    Precision at k is computed where k is the rank of the first correct match.
    """
    ap_scores = []
    
    for test_id in test_ids:
        test_embeddings = embeddings_dict[test_id]
        
        # For each image of this test ID
        for test_embedding in test_embeddings:
            # Compute similarity to all gallery IDs
            similarities = {}
            for gallery_id, gallery_embeddings in embeddings_dict.items():
                if gallery_id == test_id:
                    continue
                
                distances = [cosine(test_embedding, emb) for emb in gallery_embeddings]
                similarity = 1 - np.mean(distances)
                similarities[gallery_id] = similarity
            
            # Rank gallery IDs by similarity
            ranked_ids = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
            
            # Find rank of the correct ID
            correct_rank = None
            for rank, (gallery_id, sim) in enumerate(ranked_ids, start=1):
                if gallery_id == test_id:
                    correct_rank = rank
                    break
            
            # Average precision = 1 / rank
            if correct_rank is not None:
                ap = 1.0 / correct_rank
            else:
                ap = 0.0
            
            ap_scores.append(ap)
    
    map_score = np.mean(ap_scores) if ap_scores else 0.0
    return map_score


def analyze_threshold_impact(
    embeddings_dict: Dict[str, np.ndarray],
    test_ids: List[str],
    thresholds: List[float]
) -> Dict[float, Dict]:
    """
    For various similarity thresholds, compute how many matches would be:
    - Confident (above high threshold)
    - Moderate (between moderate and high)
    - Low (below moderate)
    """
    results = {}
    
    for threshold in thresholds:
        confident = 0
        moderate = 0
        low = 0
        correct_confident = 0
        correct_moderate = 0
        correct_low = 0
        total_above_threshold = 0
        
        for test_id in test_ids:
            test_embeddings = embeddings_dict[test_id]
            
            for test_embedding in test_embeddings:
                similarities = {}
                for gallery_id, gallery_embeddings in embeddings_dict.items():
                    if gallery_id == test_id:
                        continue
                    
                    distances = [cosine(test_embedding, emb) for emb in gallery_embeddings]
                    similarity = 1 - np.mean(distances)
                    similarities[gallery_id] = similarity
                
                best_id, best_sim = max(similarities.items(), key=lambda x: x[1])
                
                if best_sim >= threshold:
                    total_above_threshold += 1
                    if best_id == test_id:
                        confident += 1
                        correct_confident += 1
                    else:
                        confident += 1
        
        accuracy_above_threshold = (
            correct_confident / total_above_threshold 
            if total_above_threshold > 0 else 0.0
        )
        
        results[threshold] = {
            'matches_above_threshold': total_above_threshold,
            'correct_matches': correct_confident,
            'accuracy_above_threshold': accuracy_above_threshold
        }
    
    return results


def evaluate(embeddings_path: str, splits_dir: str, config: Dict) -> None:
    """
    Evaluate on held-out IDs.
    """
    # Load embeddings
    npz = np.load(embeddings_path, allow_pickle=True)
    embeddings_dict = {key: npz[key] for key in npz.files}
    logger.info(f"Loaded {len(embeddings_dict)} IDs")
    
    # Load or create splits
    try:
        train_ids, val_ids, test_ids = load_splits(splits_dir)
        logger.info(f"Loaded existing splits: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")
    except FileNotFoundError:
        logger.info("Creating new train/val/test splits...")
        all_ids = list(embeddings_dict.keys())
        train_ids, val_ids, test_ids = stratified_train_test_split(
            all_ids,
            train_ratio=config['evaluation']['train_ids'] / len(all_ids),
            val_ratio=config['evaluation']['val_ids'] / len(all_ids),
            random_seed=config['evaluation']['random_seed']
        )
        save_splits(train_ids, val_ids, test_ids, splits_dir)
        logger.info(f"Created and saved splits: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")
    
    # Compute metrics
    logger.info("\nEvaluating on validation set...")
    val_rank1 = compute_rank1_accuracy(embeddings_dict, val_ids)
    val_map = compute_map(embeddings_dict, val_ids)
    
    logger.info("\nEvaluating on test set...")
    test_rank1 = compute_rank1_accuracy(embeddings_dict, test_ids)
    test_map = compute_map(embeddings_dict, test_ids)
    
    # Threshold analysis on validation set
    thresholds = np.arange(0.70, 0.95, 0.05)
    threshold_results = analyze_threshold_impact(embeddings_dict, val_ids, thresholds)
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"\nValidation Set ({len(val_ids)} IDs):")
    print(f"  Rank-1 Accuracy: {val_rank1*100:.1f}%")
    print(f"  Mean Average Precision (mAP): {val_map:.3f}")
    
    print(f"\nTest Set ({len(test_ids)} IDs):")
    print(f"  Rank-1 Accuracy: {test_rank1*100:.1f}%")
    print(f"  Mean Average Precision (mAP): {test_map:.3f}")
    
    print(f"\nThreshold Analysis (validation set):")
    print(f"{'Threshold':<12} {'Matches':<12} {'Correct':<12} {'Accuracy':<12}")
    print("-"*48)
    for threshold in sorted(threshold_results.keys()):
        result = threshold_results[threshold]
        print(f"{threshold:.2f}       {result['matches_above_threshold']:<12} "
              f"{result['correct_matches']:<12} "
              f"{result['accuracy_above_threshold']*100:.1f}%")
    
    print("\n" + "="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate retrieval system')
    parser.add_argument('--embeddings', type=str, default='data/embeddings/embeddings.npz',
                        help='Path to embeddings file')
    parser.add_argument('--splits', type=str, default='data/splits',
                        help='Directory for train/val/test splits')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Config file')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    evaluate(args.embeddings, args.splits, config)
