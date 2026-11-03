"""
Similarity matching: retrieve top-k candidates for a query image.
"""

import os
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

from feature_extractor import ResNet18Extractor
from utils import load_config, setup_logging, load_json, save_json


logger = setup_logging()


class SalamanderMatcher:
    """Retrieval system for salamander identification."""
    
    def __init__(self, embeddings_path: str, metadata_path: str, config: Dict):
        self.config = config
        self.extractor = ResNet18Extractor(config)
        
        # Load embeddings
        npz = np.load(embeddings_path, allow_pickle=True)
        self.embeddings_dict = {key: npz[key] for key in npz.files}
        logger.info(f"Loaded embeddings for {len(self.embeddings_dict)} IDs")
        
        # Load metadata
        self.metadata = pd.read_csv(metadata_path)
        logger.info(f"Loaded metadata for {len(self.metadata)} images")
    
    def query(self, image_path: str) -> Dict:
        """
        Match a query image against the gallery.
        
        Returns:
        {
            'query_image': str,
            'matches': [
                {
                    'rank': int,
                    'salamander_id': str,
                    'similarity': float,
                    'confidence': str,  # 'high', 'moderate', 'low'
                    'count': int  # number of images for this ID in gallery
                }
            ],
            'flag': str,  # 'confident_match', 'review_recommended', 'potentially_new'
            'reason': str
        }
        """
        # Extract embedding for query
        query_embedding = self.extractor.extract_embedding(image_path)
        if query_embedding is None:
            return {
                'query_image': image_path,
                'error': 'Failed to extract embedding',
                'matches': [],
                'flag': 'error'
            }
        
        # Compute similarity to each ID's embeddings
        similarities = {}
        for salamander_id, embeddings in self.embeddings_dict.items():
            # Average similarity across all images of this ID
            distances = [cosine(query_embedding, emb) for emb in embeddings]
            similarity = 1 - np.mean(distances)  # Convert distance to similarity
            similarities[salamander_id] = similarity
        
        # Get top-k candidates
        top_k = self.config['matching']['top_k']
        top_ids = sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        # Format matches
        matches = []
        high_threshold = self.config['matching']['high_confidence_threshold']
        moderate_threshold = self.config['matching']['moderate_confidence_threshold']
        
        for rank, (salamander_id, similarity) in enumerate(top_ids, start=1):
            if similarity >= high_threshold:
                confidence = 'high'
            elif similarity >= moderate_threshold:
                confidence = 'moderate'
            else:
                confidence = 'low'
            
            # Count images for this ID
            count = len(self.embeddings_dict[salamander_id])
            
            matches.append({
                'rank': rank,
                'salamander_id': salamander_id,
                'similarity': float(similarity),
                'confidence': confidence,
                'count': int(count)
            })
        
        # Determine flag
        if len(matches) == 0:
            flag = 'potentially_new'
            reason = 'No candidates in gallery.'
        elif matches[0]['confidence'] == 'high':
            flag = 'confident_match'
            reason = f"Top match: {matches[0]['salamander_id']} (similarity {matches[0]['similarity']:.3f})"
        elif matches[0]['confidence'] == 'moderate':
            flag = 'review_recommended'
            reason = 'Moderate confidence on top candidate; biologist review recommended.'
        else:
            flag = 'potentially_new'
            reason = 'All candidates have low similarity. Image may represent a new individual.'
        
        return {
            'query_image': os.path.basename(image_path),
            'matches': matches,
            'flag': flag,
            'reason': reason
        }


def main():
    parser = argparse.ArgumentParser(description='Match a query salamander image')
    parser.add_argument('--query', type=str, required=True,
                        help='Path to query image')
    parser.add_argument('--embeddings', type=str, default='data/embeddings/embeddings.npz',
                        help='Path to embeddings file')
    parser.add_argument('--metadata', type=str, default='data/embeddings/metadata.csv',
                        help='Path to metadata file')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Config file')
    parser.add_argument('--output', type=str, default=None,
                        help='Save results to JSON (optional)')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    matcher = SalamanderMatcher(args.embeddings, args.metadata, config)
    
    result = matcher.query(args.query)
    
    # Print results
    print("\n" + "="*60)
    print(f"Query: {result['query_image']}")
    print("="*60)
    print(f"Flag: {result['flag'].upper()}")
    print(f"Reason: {result['reason']}\n")
    
    if result['matches']:
        print("Top Candidates:")
        for match in result['matches'][:config['matching']['review_top_k']]:
            bar_length = int(match['similarity'] * 20)
            bar = '█' * bar_length + '░' * (20 - bar_length)
            print(f"  {match['rank']}. {match['salamander_id']:<15} {bar} "
                  f"{match['similarity']:.3f} ({match['confidence']}, "
                  f"{match['count']} images)")
    else:
        print("No candidates found.")
    
    print()
    
    # Save if requested
    if args.output:
        save_json(result, args.output)
        logger.info(f"Saved results to {args.output}")


if __name__ == '__main__':
    main()
