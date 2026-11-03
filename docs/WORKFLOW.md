# Workflow Guide

This document walks through the complete pipeline step-by-step.

## Week 1: Data Preparation & Quality Review

### Step 1.1: Organize Images

Organize raw salamander images by SalamanderID (from the cleaned spreadsheet):

```bash
# Create directory structure
mkdir -p data/raw

# For each SalamanderID, create a subdirectory and copy images
mkdir -p data/raw/GC2-01
cp /archive/GC2-01_*.jpg data/raw/GC2-01/

mkdir -p data/raw/GC2-02
cp /archive/GC2-02_*.jpg data/raw/GC2-02/

# etc. for all ~600 unique IDs
```

**Tip:** If you have images in a flat directory, you can organize them by parsing filenames:

```bash
# Example: rename GC2-01_2023_01.jpg to data/raw/GC2-01/GC2-01_2023_01.jpg
for img in *.jpg; do
    id=$(echo $img | sed 's/_.*//g')
    mkdir -p data/raw/$id
    mv $img data/raw/$id/
done
```

### Step 1.2: Manual Quality Review

Open a Jupyter notebook to review a sample of images and set preprocessing thresholds:

```bash
jupyter notebook
# Open notebooks/01_manual_qc.ipynb
```

In the notebook:
1. Load ~100 first-listed IDs (e.g., `GC2-01`, `GC2-02`, ..., `GC3-10`)
2. For each, display:
   - The image
   - Blur score (Laplacian variance)
   - Brightness (mean pixel value)
   - Contrast (std dev of pixel values)
3. Mark images as "keep" or "discard" based on visual inspection
4. Determine threshold values:
   - Blur threshold: What's the minimum variance you'd accept?
   - Brightness range: Too dark? Too bright?
   - Contrast minimum: Can you see spot patterns clearly?

### Step 1.3: Adjust Configuration

Based on your manual review, update `configs/config.yaml`:

```yaml
preprocessing:
  blur_threshold: 120         # Increase if too strict; decrease if too loose
  min_brightness: 40
  max_brightness: 220
  min_contrast: 30
```

**Iterate:** If preprocessing later rejects most images, revisit thresholds.

---

## Week 2–3: Preprocessing & Feature Extraction

### Step 2.1: Preprocess Images

Run the preprocessing pipeline to filter and prepare images:

```bash
python src/preprocess.py \
    --input data/raw \
    --output data/processed \
    --config configs/config.yaml
```

**Output:**
- Processed images in `data/processed/` (filtered by quality)
- Report in `data/preprocessing_report.json` with pass/fail details

**Check the report:**
```python
import json
with open('data/preprocessing_report.json') as f:
    report = json.load(f)
    print(f"Passed: {report['success']} images")
    print(f"Failed: {report['failed']} images")
    print(f"Failures:\n{report['failures_by_reason']}")
```

If the failure rate is too high (>50%), adjust thresholds and re-run.

### Step 2.2: Extract ResNet18 Embeddings

Extract feature vectors for all processed images:

```bash
python src/feature_extractor.py \
    --input data/processed \
    --output data/embeddings \
    --config configs/config.yaml
```

**Output:**
- `data/embeddings/embeddings.npz`: Feature vectors (512-dim per image)
- `data/embeddings/metadata.csv`: Image-to-ID mapping

**Verify:**
```python
import numpy as np
emb = np.load('data/embeddings/embeddings.npz', allow_pickle=True)
print(f"Loaded {len(emb.files)} unique IDs")
print(f"Sample: GC2-01 has {len(emb['GC2-01'])} images")
print(f"Embedding shape: {emb['GC2-01'][0].shape}")  # Should be (512,)
```

---

## Week 3–4: Evaluation & Threshold Tuning

### Step 3.1: Evaluate on Held-Out IDs

Run the evaluation pipeline to measure retrieval performance:

```bash
python src/evaluate.py \
    --embeddings data/embeddings/embeddings.npz \
    --splits data/splits \
    --config configs/config.yaml
```

**What happens:**
1. If `data/splits/` doesn't exist, splits are created:
   - ~550 training IDs (gallery)
   - ~25 validation IDs (threshold tuning)
   - ~50 test IDs (final evaluation)
2. Rank-1 accuracy and mAP are computed

**Expected output:**
```
Rank-1 Accuracy (validation): ~70–85% (depends on image quality)
mAP: ~0.80–0.90

Threshold Analysis:
Threshold   Matches  Correct  Accuracy
0.70        1234     900      73.0%
0.75        1100     880      80.0%
0.80        950      900      94.7%
0.85        800      790      98.8%
0.90        600      590      98.3%
```

### Step 3.2: Threshold Tuning

Open the threshold tuning notebook to visualize results:

```bash
jupyter notebook notebooks/03_threshold_tuning.ipynb
```

Use the analysis to set matching thresholds in `configs/config.yaml`:

```yaml
matching:
  high_confidence_threshold: 0.85      # Match is confident if > this
  moderate_confidence_threshold: 0.75  # Review recommended if between 0.75–0.85
```

**Decision rule:**
- **High (≥ 0.85):** System suggests this ID; high confidence
- **Moderate (0.75–0.85):** Return top 3 candidates for biologist review
- **Low (< 0.75):** Flag as "potentially new individual"

---

## Week 4: Deployment & Querying

### Step 4.1: Test on a Query Image

Once thresholds are tuned and final metrics look good, test the matcher on a new image:

```bash
python src/matcher.py \
    --query path/to/unknown_salamander.jpg \
    --embeddings data/embeddings/embeddings.npz \
    --metadata data/embeddings/metadata.csv \
    --config configs/config.yaml \
    --output results/match_result.json
```

**Console output:**
```
============================================================
Query: unknown_salamander.jpg
============================================================
Flag: REVIEW_RECOMMENDED
Reason: Moderate confidence on top candidate; biologist review recommended.

Top Candidates:
  1. GC2-01         ████████████████░░░░ 0.862 (high, 3 images)
  2. GC2-03         ███████████░░░░░░░░░ 0.781 (moderate, 2 images)
  3. GC3-01         ██████████░░░░░░░░░░ 0.765 (moderate, 4 images)
```

**JSON result** (saved to `results/match_result.json`):
```json
{
  "query_image": "unknown_salamander.jpg",
  "matches": [
    {
      "rank": 1,
      "salamander_id": "GC2-01",
      "similarity": 0.862,
      "confidence": "high",
      "count": 3
    },
    {
      "rank": 2,
      "salamander_id": "GC2-03",
      "similarity": 0.781,
      "confidence": "moderate",
      "count": 2
    }
  ],
  "flag": "review_recommended",
  "reason": "Moderate confidence on top candidate; biologist review recommended."
}
```

### Step 4.2: Interpret Results

**Confident match (flag = "confident_match"):**
- System is highly confident this is a recaptured salamander
- Return suggested ID and similarity score

**Review recommended (flag = "review_recommended"):**
- Top match is moderate confidence
- Return top 3 candidates for biologist to visually compare
- Biologist makes final call

**Potentially new (flag = "potentially_new"):**
- All similarity scores are below threshold
- This may be a new individual not yet in the database
- Flag for manual annotation and addition to gallery if confirmed

---

## Ongoing Maintenance

### Adding New Captures

When new salamander photos arrive:

1. **Organize:** Place in `data/raw/{SalamanderID}/`
2. **Re-preprocess:** `python src/preprocess.py ...`
3. **Re-extract embeddings:** `python src/feature_extractor.py ...`
4. **Optional—re-evaluate:** `python src/evaluate.py ...` to check if performance changed

### Updating the Gallery

If a "potentially new" salamander is confirmed as a new individual:

1. Assign it a new SalamanderID
2. Create directory: `mkdir -p data/raw/{NewID}`
3. Copy image(s)
4. Re-run preprocessing and embedding extraction
5. The system will automatically include it in future matches

### Monitoring Performance

Periodically (e.g., monthly):

```bash
python src/evaluate.py --embeddings data/embeddings/embeddings.npz --splits data/splits
```

If accuracy drops significantly, it may indicate:
- Image quality degradation (check preprocessing report)
- Noisy labels (ID misassignment in original data)
- Need for threshold adjustment

---

## Troubleshooting

### Low Preprocessing Pass Rate

**Symptom:** 50%+ of images are rejected in preprocessing

**Causes:**
- Thresholds are too strict
- Images are genuinely poor quality (bad lighting, blur, occlusion)

**Fix:**
- Review thresholds in `configs/config.yaml`
- Manually inspect rejected images in `data/preprocessing_report.json`
- If legitimate images are rejected, lower thresholds
- If poor images pass, raise thresholds

### Low Rank-1 Accuracy

**Symptom:** Rank-1 accuracy is below 60%

**Causes:**
- Too many image quality issues (thresholds too loose)
- ID labels contain errors (mislabeled individuals)
- Lighting/angle variation is too high

**Fix:**
- Increase preprocessing strictness (higher blur/contrast thresholds)
- Manually verify a sample of ID labels
- If lighting is inconsistent, consider preprocessing normalization (e.g., histogram equalization)

### No Confident Matches on Clean Test Cases

**Symptom:** Even images from known, recaptured individuals get low similarity scores

**Cause:**
- Spot patterns change significantly (growth, injury, shedding)
- ResNet18 (ImageNet pretrained) doesn't capture fine dorsal details

**Short-term fix:**
- Lower similarity thresholds in config
- Return top 5 candidates instead of 1

**Long-term consideration:**
- Collect more training data
- Fine-tune ResNet18 on a curated subset (if time permits)
- Explore domain-specific architectures (e.g., metric learning networks)

### Running Out of Memory

**If embeddings NPZ is very large:**
- Use CPU for extraction (set `device: "cpu"`)
- Batch-process embeddings and save separately if needed

---

## Summary Timeline

| Week | Task | Output |
|------|------|--------|
| 1 | Manual QC, threshold tuning | Updated `configs/config.yaml` |
| 2 | Preprocess images | `data/processed/`, preprocessing report |
| 2–3 | Extract embeddings | `data/embeddings/embeddings.npz`, metadata |
| 3–4 | Evaluate, tune thresholds | Rank-1 accuracy, mAP, train/val/test splits |
| 4 | Deploy and test matcher | JSON results for query images |

---

For troubleshooting and more details, see `SETUP.md` and `DATA_FORMAT.md`.
