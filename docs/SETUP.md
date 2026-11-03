# Setup and Installation

## Prerequisites

- Python 3.8 or later
- pip or conda
- Git (optional, for cloning)

## Environment Setup

### Option 1: Virtual Environment (recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Option 2: Conda

```bash
conda create -n salamander python=3.8
conda activate salamander
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## GPU Support (Optional)

If you have a CUDA-capable GPU and want to speed up embedding extraction:

```bash
# Replace the default PyTorch CPU with GPU version
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Then update `configs/config.yaml`:
```yaml
feature_extraction:
  device: "cuda"
```

## Verify Installation

```bash
python -c "import torch; print(torch.__version__)"
python -c "import cv2; print(cv2.__version__)"
python -c "import torchvision; print(torchvision.__version__)"
```

All should print version numbers without errors.

## Project Structure

```
salamander-id-system/
├── configs/
│   └── config.yaml                 # Configuration (thresholds, paths, etc.)
├── data/
│   ├── raw/                        # Original images (user-provided)
│   ├── processed/                  # Filtered, cropped images
│   ├── embeddings/                 # Feature vectors and metadata
│   └── splits/                     # Train/val/test ID lists
├── src/
│   ├── preprocess.py               # Image quality filtering
│   ├── feature_extractor.py        # ResNet18 embeddings
│   ├── matcher.py                  # Similarity search
│   ├── evaluate.py                 # Evaluation metrics
│   └── utils.py                    # Shared utilities
├── notebooks/
│   ├── 01_manual_qc.ipynb          # Manual quality review
│   ├── 02_preprocessing_validation.ipynb
│   └── 03_threshold_tuning.ipynb
├── results/
│   └── .gitkeep                    # Evaluation results
└── README.md                        # This file
```

## Next Steps

1. **Organize your data:**
   - Create subdirectories in `data/raw/` for each SalamanderID
   - Place images in `data/raw/{SalamanderID}/{image.jpg}`
   - See `DATA_FORMAT.md` for more details

2. **Manual quality review:**
   - Open `notebooks/01_manual_qc.ipynb` in Jupyter
   - Review ~100 first-listed IDs
   - Adjust thresholds in `configs/config.yaml`

3. **Preprocess images:**
   ```bash
   python src/preprocess.py --input data/raw --output data/processed --config configs/config.yaml
   ```

4. **Extract embeddings:**
   ```bash
   python src/feature_extractor.py --input data/processed --output data/embeddings --config configs/config.yaml
   ```

5. **Evaluate:**
   ```bash
   python src/evaluate.py --embeddings data/embeddings/embeddings.npz --splits data/splits --config configs/config.yaml
   ```

## Troubleshooting

**ImportError: No module named 'torch'**
- Ensure you've activated the virtual environment
- Reinstall: `pip install torch torchvision`

**CUDA out of memory**
- Switch to CPU: Edit `configs/config.yaml` and set `device: "cpu"`

**Images not found in data/raw/**
- Check directory structure: should be `data/raw/{SalamanderID}/{image.jpg}`
- Ensure image filenames end with `.jpg`, `.jpeg`, or `.png`

**OpenCV error: (-5:Bad argument) in function 'cvtColor'**
- Images may be corrupted or in an unsupported format
- Try converting to standard RGB JPEG first

## Jupyter Notebooks

To use the interactive notebooks:

```bash
jupyter notebook
```

Then navigate to `notebooks/` and open the `.ipynb` files.

---

For more details, see `WORKFLOW.md` and `DATA_FORMAT.md`.
