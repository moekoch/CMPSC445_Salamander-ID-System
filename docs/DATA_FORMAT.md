# Data Format Specification

## Directory Structure

All images must be organized by SalamanderID:

```
data/raw/
├── GC2-01/
│   ├── GC2-01_2023_01.jpg
│   ├── GC2-01_2024_03.jpg
│   └── GC2-01_2025_12.jpg
├── GC2-02/
│   ├── GC2-02_2022_15.jpg
│   └── GC2-02_2024_08.jpg
├── GC3-01/
│   ├── GC3-01_2023_02.jpg
│   └── ...
└── ...
```

**Key points:**
- Each subdirectory must be named after a unique SalamanderID
- All images within a subdirectory represent the same individual (potentially from different capture dates)
- Image filenames can be anything, but should be descriptive (e.g., `{ID}_{year}_{capture_event}.jpg`)
- Supported formats: `.jpg`, `.jpeg`, `.png`

## SalamanderID Format

SalamanderIDs from the spreadsheet may have inconsistent formatting:
- `GC2-01`, `GC2-1`, `GC2 #1`, `GC2 -1` may all refer to the same individual

**The system uses the cleaned/canonical ID from the spreadsheet.** If you're unsure, refer to the `Balanced_Candidates` tab in the cleaned spreadsheet, which lists the IDs used for preprocessing.

## Example Data Setup

```bash
# Copy images from archive to data/raw/
# Organize by ID

mkdir -p data/raw/GC2-01
cp /archive/GC2-01_*.jpg data/raw/GC2-01/

mkdir -p data/raw/GC2-02
cp /archive/GC2-02_*.jpg data/raw/GC2-02/

# etc.
```

## Image Quality Expectations

The preprocessing pipeline will filter images based on:

1. **Blur:** Laplacian variance > 120 (adjustable in config)
2. **Brightness:** 40–220 on 0–255 scale (adjustable)
3. **Contrast:** Standard deviation of pixel values > 30 (adjustable)

**Best practices for capturing salamanders:**
- Dorsal (back) view with clear, bright lighting
- Minimize shadows and glare
- Ensure the entire dorsal surface is visible and in focus
- Consistent camera angle and distance across multiple captures of the same individual

## Metadata After Preprocessing

After running `src/preprocess.py`, two files are generated:

### `data/processed/`
Directory structure mirrors `data/raw/`:
```
data/processed/
├── GC2-01/
│   ├── GC2-01_2023_01.jpg
│   └── GC2-01_2024_03.jpg
└── ...
```

Images that failed quality checks are not included.

### `data/preprocessing_report.json`
Summary of preprocessing:
```json
{
  "success": 4523,
  "failed": 522,
  "failures_by_reason": {
    "failed_quality: blur": 200,
    "failed_quality: brightness": 180,
    "failed_quality: contrast": 100,
    "failed_to_load": 42
  },
  "details": {
    "GC2-01": [
      {
        "image": "GC2-01_2023_01.jpg",
        "status": "success"
      },
      {
        "image": "GC2-01_2024_03.jpg",
        "status": "failed_quality: blur"
      }
    ]
  }
}
```

Use this to identify which images should be retaken or which thresholds to adjust.

## Embeddings After Feature Extraction

After running `src/feature_extractor.py`:

### `data/embeddings/embeddings.npz`
Binary NumPy file containing all embeddings:
```
embeddings_dict = np.load('data/embeddings/embeddings.npz')
embeddings_dict['GC2-01']  # Shape: (N, 512) where N = number of images for GC2-01
```

### `data/embeddings/metadata.csv`
CSV with one row per image:
```
salamander_id,image_path,filename,embedding_id
GC2-01,data/processed/GC2-01/GC2-01_2023_01.jpg,GC2-01_2023_01.jpg,0
GC2-01,data/processed/GC2-01/GC2-01_2024_03.jpg,GC2-01_2024_03.jpg,1
GC2-02,data/processed/GC2-02/GC2-02_2022_15.jpg,GC2-02_2022_15.jpg,2
...
```

## Train/Val/Test Splits

After running `src/evaluate.py`, splits are created in `data/splits/`:

```
data/splits/
├── train_ids.json      # ~550 IDs for gallery
├── val_ids.json        # ~25 IDs for threshold tuning
└── test_ids.json       # ~50 IDs for final evaluation
```

Each file contains a JSON list of SalamanderIDs:
```json
["GC2-01", "GC2-03", "GC3-01", ...]
```

## Adding New Images

If you capture additional salamanders:

1. Identify the SalamanderID (from field notes or biologist)
2. Create directory if needed: `mkdir -p data/raw/{SalamanderID}`
3. Copy image(s): `cp image.jpg data/raw/{SalamanderID}/`
4. Re-run preprocessing and embedding extraction to include new images

## Known Issues in Original Spreadsheet

The cleaned spreadsheet contains:
- **1,308 date/year conflicts** (e.g., 2022 sheet with 2026 dates)
- **1,297 same-year duplicate records** (likely multiple images from one capture event)
- **28 missing IDs**

The `Balanced_Candidates` tab selects clean, unique ID records suitable for training. If you use the raw spreadsheet, review these carefully.

---

For workflow details, see `WORKFLOW.md`.
