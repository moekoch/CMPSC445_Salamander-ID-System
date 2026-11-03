# Salamander Identification System

A retrieval-based computer vision pipeline for identifying recaptured salamanders from dorsal spot patterns using CNN ResNet18 feature extraction and nearest-neighbor matching.

## Overview

This project will implement a **retrieval + ranking pipeline**, not a classifier:
- Extracts ResNet18 embeddings from salamander dorsal images.
- Matches new images against a reference gallery of known IDs.
- Returns top-k candidates with similarity scores and confidence flags.
- Flags low-confidence matches for human review.

## Repository Structure

```
.
├── data/
│   ├── raw/                      # Original salamander images (user-provided)
│   ├── processed/                # Preprocessed images (filtered, cropped, QC'd)
│   ├── embeddings/               # Saved ResNet18 feature vectors
│   └── splits/                   # Train/val/test IDs
├── src/
│   ├── preprocess.py             # Image filtering, blur detection, cropping
│   ├── feature_extractor.py      # ResNet18 embedding pipeline
│   ├── matcher.py                # Similarity search and candidate ranking
│   ├── evaluate.py               # Rank-1 accuracy, mAP, threshold analysis
│   └── utils.py                  # Shared utilities
├── notebooks/
│   ├── 01_manual_qc.ipynb        # Interactive review of ~100 first IDs
│   ├── 02_preprocessing_validation.ipynb
│   └── 03_threshold_tuning.ipynb
├── configs/
│   └── config.yaml               # Thresholds, paths, hyperparameters
├── results/
│   └── .gitkeep                  # Evaluation results, embeddings metadata
├── tests/
│   └── test_preprocessing.py     # Unit tests
├── docs/
│   ├── SETUP.md                  # Installation and dependency setup
│   ├── DATA_FORMAT.md            # Input data structure expectations
│   └── WORKFLOW.md               # Step-by-step usage guide
└── requirements.txt              # Python dependencies
```

## Quick Start

1. **Set up environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Organize images:**
   - Place raw salamander images in `data/raw/` structured as `data/raw/{SalamanderID}/{image.jpg}`
   - See `docs/DATA_FORMAT.md` for details.

3. **Manual QC (Week 1):**
   - Open `notebooks/01_manual_qc.ipynb`.
   - Review ~100 first-listed IDs, note quality issues.
   - Adjust preprocessing thresholds in `configs/config.yaml`.

4. **Preprocess images:**
   ```bash
   python src/preprocess.py --input data/raw --output data/processed --config configs/config.yaml
   ```

5. **Extract embeddings:**
   ```bash
   python src/feature_extractor.py --input data/processed --output data/embeddings --config configs/config.yaml
   ```

6. **Evaluate on held-out IDs:**
   ```bash
   python src/evaluate.py --embeddings data/embeddings --splits data/splits --config configs/config.yaml
   ```

7. **Match a new image:**
   ```bash
   python src/matcher.py --query path/to/new_image.jpg --embeddings data/embeddings --config configs/config.yaml
   ```

## Key Files to Customize

- **`configs/config.yaml`:** Thresholds for blur, brightness, similarity scores, and cropping parameters.
- **`src/preprocess.py`:** Add custom filters or region-of-interest (ROI) detection.
- **`notebooks/01_manual_qc.ipynb`:** Collect feedback and refine thresholds iteratively.

## Data Split Strategy

The system splits by **individual ID**, not by image:
- **Training gallery:** ~550 IDs with their images.
- **Validation:** ~25 IDs for threshold tuning.
- **Held-out test:** ~50 IDs for final evaluation.

This prevents same-individual photos from leaking into train/test and ensures evaluation reflects real-world retrieval performance.

## Output Format

Matcher returns JSON:
```json
{
  "query_image": "unknown_salamander.jpg",
  "matches": [
    {
      "rank": 1,
      "salamander_id": "GC2-01",
      "similarity": 0.89,
      "confidence": "high",
      "gallery_image": "GC2-01_2023_01.jpg"
    },
    {
      "rank": 2,
      "salamander_id": "GC2-03",
      "similarity": 0.81,
      "confidence": "moderate",
      "gallery_image": "GC2-03_2022_15.jpg"
    }
  ],
  "flag": "review_recommended",
  "reason": "Moderate confidence; consider top 3 candidates."
}
```

## Evaluation Metrics

- **Rank-1 Retrieval Accuracy:** % of held-out IDs correctly matched at rank 1.
- **Mean Average Precision (mAP):** Area under recall curve for all held-out IDs.
- **Confidence Calibration:** Similarity score distribution for true vs. false matches.

See `notebooks/03_threshold_tuning.ipynb` for visualization.

## Limitations & Known Issues

- **No image quality metadata:** Manual QC and filtering required upfront.
- **ID labels not verified:** Preprocessed data uses spreadsheet IDs as-is; duplicates or errors will propagate.
- **ResNet18 trained on ImageNet:** Generic features; fine-tuning not recommended with ~600 noisy classes.
- **Same-year duplicates:** The original spreadsheet has ~1,297 same-year duplicate records; these are excluded from training.

## Next Steps

1. Place images in `data/raw/`.
2. Run `01_manual_qc.ipynb` on a sample.
3. Adjust config and run preprocessing.
4. Extract embeddings and evaluate on held-out IDs.
5. Deploy the matcher for production queries.

## Dependencies

- Python 3.8+
- PyTorch, torchvision
- OpenCV (image processing)
- NumPy, Pandas, Scikit-learn
- PyYAML (configuration)

See `requirements.txt` for exact versions.

## Notable References

- ResNet: He et al., "Deep Residual Learning for Image Recognition" (2015)
- Metric learning & retrieval: Goodfellow et al., "Deep Learning" Ch. 6.
- Biometrics best practices: Meuwly et al., "Pattern Evidence" in forensic context (applicable to animal ID).
