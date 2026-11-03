"""
Image preprocessing: blur detection, lighting assessment, and cropping.
Filters out low-quality images and prepares them for embedding extraction.
"""

import os
import argparse
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from utils import load_config, setup_logging, load_image_paths, ensure_dir


logger = setup_logging()


def estimate_blur(image: np.ndarray) -> float:
    """
    Estimate blur using Laplacian variance.
    Higher value = sharper image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var


def estimate_brightness(image: np.ndarray) -> float:
    """
    Estimate overall brightness (0–255).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


def estimate_contrast(image: np.ndarray) -> float:
    """
    Estimate contrast using standard deviation of pixel values.
    Higher value = higher contrast.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.std(gray)


def estimate_saturation(image: np.ndarray) -> float:
    """
    Estimate color saturation. Helps detect grayscale or washed-out images.
    Returns mean saturation in HSV space (0–255).
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    return np.mean(saturation)


def assess_image_quality(image: np.ndarray, config: Dict) -> Dict[str, any]:
    """
    Assess image quality and return metrics + pass/fail flags.
    """
    blur = estimate_blur(image)
    brightness = estimate_brightness(image)
    contrast = estimate_contrast(image)
    saturation = estimate_saturation(image)
    
    # Check thresholds
    passes_blur = blur >= config['preprocessing']['blur_threshold']
    passes_brightness = (
        config['preprocessing']['min_brightness'] <= brightness <= 
        config['preprocessing']['max_brightness']
    )
    passes_contrast = contrast >= config['preprocessing']['min_contrast']
    
    quality_score = passes_blur and passes_brightness and passes_contrast
    
    return {
        'blur': blur,
        'brightness': brightness,
        'contrast': contrast,
        'saturation': saturation,
        'passes_blur': passes_blur,
        'passes_brightness': passes_brightness,
        'passes_contrast': passes_contrast,
        'quality_score': quality_score,
        'failures': [
            f for flag, name in [
                (passes_blur, 'blur'),
                (passes_brightness, 'brightness'),
                (passes_contrast, 'contrast'),
            ] if not flag
        ]
    }


def crop_to_dorsal_region(image: np.ndarray, padding: float = 0.1) -> np.ndarray:
    """
    Simple heuristic: crop to the center region where dorsal spots are most likely.
    In practice, you may need to refine this based on manual review.
    
    Current approach: remove edges, assume dorsal region occupies center 70–80% of image.
    """
    h, w = image.shape[:2]
    
    # Crop margins (10% padding on each side)
    x_start = int(w * padding)
    x_end = int(w * (1 - padding))
    y_start = int(h * padding)
    y_end = int(h * (1 - padding))
    
    cropped = image[y_start:y_end, x_start:x_end]
    return cropped


def resize_image(image: np.ndarray, target_size: int = 224) -> np.ndarray:
    """Resize image to target size for ResNet18."""
    return cv2.resize(image, (target_size, target_size))


def preprocess_image(
    image_path: str,
    output_dir: str,
    salamander_id: str,
    config: Dict
) -> Tuple[bool, str]:
    """
    Load, quality-check, crop, and resize a single image.
    
    Returns: (success: bool, status: str)
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return False, "failed_to_load"
        
        # Assess quality
        quality = assess_image_quality(image, config)
        if not quality['quality_score']:
            reason = ', '.join(quality['failures'])
            return False, f"failed_quality: {reason}"
        
        # Crop to dorsal region
        cropped = crop_to_dorsal_region(image)
        
        # Resize
        resized = resize_image(cropped, config['preprocessing']['output_size'])
        
        # Save
        ensure_dir(os.path.join(output_dir, salamander_id))
        output_path = os.path.join(output_dir, salamander_id, os.path.basename(image_path))
        cv2.imwrite(output_path, resized)
        
        return True, "success"
    
    except Exception as e:
        return False, f"error: {str(e)}"


def preprocess_dataset(input_dir: str, output_dir: str, config: Dict) -> None:
    """
    Preprocess all images in the dataset.
    Saves quality reports and filtered images.
    """
    ensure_dir(output_dir)
    
    image_paths = load_image_paths(input_dir)
    logger.info(f"Found {len(image_paths)} unique salamander IDs")
    
    total_images = sum(len(paths) for paths in image_paths.values())
    logger.info(f"Found {total_images} total images")
    
    results = {
        'success': 0,
        'failed': 0,
        'failures_by_reason': {},
        'details': {}
    }
    
    with tqdm(total=total_images, desc="Processing images") as pbar:
        for salamander_id, paths in image_paths.items():
            results['details'][salamander_id] = []
            
            for image_path in paths:
                success, status = preprocess_image(
                    image_path, output_dir, salamander_id, config
                )
                
                if success:
                    results['success'] += 1
                else:
                    results['failed'] += 1
                    results['failures_by_reason'][status] = (
                        results['failures_by_reason'].get(status, 0) + 1
                    )
                
                results['details'][salamander_id].append({
                    'image': os.path.basename(image_path),
                    'status': status
                })
                
                pbar.update(1)
    
    # Log summary
    logger.info(f"\n=== Preprocessing Summary ===")
    logger.info(f"Passed: {results['success']} images")
    logger.info(f"Failed: {results['failed']} images")
    logger.info(f"Pass rate: {100*results['success']/total_images:.1f}%")
    logger.info(f"\nFailure breakdown:")
    for reason, count in results['failures_by_reason'].items():
        logger.info(f"  {reason}: {count}")
    
    # Save detailed report
    import json
    report_path = os.path.join(output_dir, '..', 'preprocessing_report.json')
    ensure_dir(os.path.dirname(report_path))
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Detailed report saved to {report_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess salamander images')
    parser.add_argument('--input', type=str, default='data/raw',
                        help='Input directory (default: data/raw)')
    parser.add_argument('--output', type=str, default='data/processed',
                        help='Output directory (default: data/processed)')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Config file (default: configs/config.yaml)')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    preprocess_dataset(args.input, args.output, config)
