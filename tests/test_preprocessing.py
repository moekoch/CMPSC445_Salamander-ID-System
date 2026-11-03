"""
Unit tests for preprocessing module.
"""

import os
import tempfile
import unittest

import cv2
import numpy as np

from src.preprocess import (
    estimate_blur,
    estimate_brightness,
    estimate_contrast,
    crop_to_dorsal_region,
    resize_image
)


class TestImageQuality(unittest.TestCase):
    """Test image quality estimation functions."""
    
    def test_estimate_blur_sharp_image(self):
        """Sharp image should have high blur score."""
        # Create a checkerboard pattern (sharp edges)
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        image[::10, :] = 255
        image[:, ::10] = 255
        
        blur = estimate_blur(image)
        self.assertGreater(blur, 100)  # Should be sharp
    
    def test_estimate_blur_blurry_image(self):
        """Blurry image should have low blur score."""
        # Create a smooth gradient (blurry)
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        for i in range(224):
            image[i, :] = int(255 * i / 224)
        
        blur = estimate_blur(image)
        self.assertLess(blur, 50)  # Should be blurry
    
    def test_estimate_brightness_light_image(self):
        """Light image should have high brightness score."""
        image = np.ones((224, 224, 3), dtype=np.uint8) * 200
        brightness = estimate_brightness(image)
        self.assertGreater(brightness, 150)
    
    def test_estimate_brightness_dark_image(self):
        """Dark image should have low brightness score."""
        image = np.ones((224, 224, 3), dtype=np.uint8) * 50
        brightness = estimate_brightness(image)
        self.assertLess(brightness, 100)
    
    def test_estimate_contrast_high_contrast(self):
        """High-contrast image should have high contrast score."""
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        image[::2, :] = 255  # Alternating black/white rows
        contrast = estimate_contrast(image)
        self.assertGreater(contrast, 50)
    
    def test_estimate_contrast_low_contrast(self):
        """Low-contrast image should have low contrast score."""
        image = np.ones((224, 224, 3), dtype=np.uint8) * 128
        contrast = estimate_contrast(image)
        self.assertLess(contrast, 20)


class TestImageProcessing(unittest.TestCase):
    """Test image processing functions."""
    
    def setUp(self):
        """Create a temporary directory."""
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up temporary directory."""
        import shutil
        shutil.rmtree(self.test_dir)
    
    def test_crop_to_dorsal_region(self):
        """Test cropping functionality."""
        image = np.ones((300, 400, 3), dtype=np.uint8) * 128
        cropped = crop_to_dorsal_region(image, padding=0.1)
        
        # Should crop ~10% from each side
        expected_h = int(300 * 0.8)
        expected_w = int(400 * 0.8)
        
        self.assertEqual(cropped.shape[0], expected_h)
        self.assertEqual(cropped.shape[1], expected_w)
    
    def test_resize_image(self):
        """Test image resizing."""
        image = np.ones((300, 400, 3), dtype=np.uint8) * 128
        resized = resize_image(image, target_size=224)
        
        self.assertEqual(resized.shape[0], 224)
        self.assertEqual(resized.shape[1], 224)
        self.assertEqual(resized.shape[2], 3)


if __name__ == '__main__':
    unittest.main()
