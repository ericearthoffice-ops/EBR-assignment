"""Path configuration for color normalization research project."""

from pathlib import Path

# Base directories
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_ROOT = Path(r"d:\Visual Studio 2022\EBR assignment\dataset")

# Training dataset
TRAIN_DATASET_ROOT = DATASET_ROOT / "NCT-CRC-HE-100K-NONORM" / "NCT-CRC-HE-100K-NONORM"

# Test dataset
TEST_DATASET_ROOT = DATASET_ROOT / "CRC-VAL-HE-7K" / "CRC-VAL-HE-7K"

# Experiment outputs
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments"
RESULTS_ROOT = PROJECT_ROOT / "results"

# Verify dataset exists
if not TRAIN_DATASET_ROOT.exists():
    raise FileNotFoundError(
        f"Training dataset not found at {TRAIN_DATASET_ROOT}. "
        "Please ensure NCT-CRC-HE-100K-NONORM dataset is in place."
    )

if not TEST_DATASET_ROOT.exists():
    raise FileNotFoundError(
        f"Test dataset not found at {TEST_DATASET_ROOT}. "
        "Please ensure CRC-VAL-HE-7K dataset is in place."
    )

# Class names (in order)
CLASS_NAMES = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']
NUM_CLASSES = len(CLASS_NAMES)

# Expected class distribution (approximate counts from training set)
TRAIN_CLASS_COUNTS = {
    'ADI': 10407,
    'BACK': 10566,
    'DEB': 11512,
    'LYM': 11557,
    'MUC': 8896,
    'MUS': 13536,
    'NORM': 8763,
    'STR': 10446,
    'TUM': 14317,
}
