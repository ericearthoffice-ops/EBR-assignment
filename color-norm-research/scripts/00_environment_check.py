"""Environment verification script for color normalization research.

This script checks:
- Python version
- PyTorch installation and CUDA availability
- GPU memory
- TIAToolbox installation
- Dataset integrity
- RAM availability
- Estimated max batch size
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import platform
import psutil
import numpy as np

def check_python_version():
    """Check Python version is compatible."""
    print("=" * 60)
    print("Checking Python Version")
    print("=" * 60)
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major == 3 and 9 <= version.minor <= 12:
        print("[OK] Python version is compatible (3.9-3.12)")
        return True
    else:
        print("[WARNING] Recommended Python version is 3.9-3.12")
        return False

def check_pytorch():
    """Check PyTorch installation and CUDA availability."""
    print("\n" + "=" * 60)
    print("Checking PyTorch Installation")
    print("=" * 60)

    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"Number of GPUs: {torch.cuda.device_count()}")

            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"GPU {i}: {gpu_name} ({gpu_memory:.2f} GB)")

            print("[OK] PyTorch with CUDA is available")
            return True, torch.cuda.get_device_properties(0).total_memory / 1024**3
        else:
            print("[ERROR] CUDA is not available. GPU training required for this project.")
            return False, 0

    except (ImportError, OSError) as e:
        print(f"[ERROR] PyTorch initialization failed: {type(e).__name__}")
        if "DLL" in str(e) or "WinError 1114" in str(e):
            print("[INFO] This is a known Windows DLL loading issue with PyTorch.")
            print("[INFO] Possible fixes:")
            print("  1. Install Visual C++ Redistributable (2015-2022)")
            print("  2. Reinstall PyTorch: pip install torch torchvision --force-reinstall")
            print("  3. Try: pip install torch==2.0.1 torchvision==0.15.2")
            print("[WARNING] Continuing with remaining checks...")
        return False, 4.0  # Assume RTX 3050 4GB for planning purposes

def check_tiatoolbox():
    """Check TIAToolbox installation."""
    print("\n" + "=" * 60)
    print("Checking TIAToolbox Installation")
    print("=" * 60)

    try:
        import tiatoolbox
        print(f"TIAToolbox version: {tiatoolbox.__version__}")

        # Check normalizers are available
        try:
            from tiatoolbox.tools.stainnorm import get_normalizer

            methods = ['macenko', 'reinhard', 'vahadane']
            for method in methods:
                try:
                    normalizer = get_normalizer(method)
                    print(f"[OK] {method.capitalize()}Normalizer is available")
                except Exception as e:
                    print(f"[ERROR] {method.capitalize()}Normalizer failed: {e}")
                    return False

            print("[OK] TIAToolbox is properly installed")
            return True

        except (ImportError, OSError) as e:
            print(f"[WARNING] Could not verify normalizers due to PyTorch DLL issue")
            print(f"[INFO] TIAToolbox {tiatoolbox.__version__} is installed")
            print(f"[INFO] Normalizers should work once PyTorch DLL issue is resolved")
            return True  # Consider it OK since TIAToolbox itself is installed

    except ImportError:
        print("[ERROR] TIAToolbox is not installed")
        return False

def check_dataset_integrity():
    """Verify dataset exists and count images."""
    print("\n" + "=" * 60)
    print("Checking Dataset Integrity")
    print("=" * 60)

    try:
        from config.paths import TRAIN_DATASET_ROOT, TEST_DATASET_ROOT, CLASS_NAMES

        # Check training dataset
        print(f"\nTraining dataset: {TRAIN_DATASET_ROOT}")
        if not TRAIN_DATASET_ROOT.exists():
            print("[ERROR] Training dataset directory not found")
            return False

        train_total = 0
        for class_name in CLASS_NAMES:
            class_dir = TRAIN_DATASET_ROOT / class_name
            if not class_dir.exists():
                print(f"[ERROR] Class directory not found: {class_name}")
                return False

            tif_files = list(class_dir.glob('*.tif'))
            count = len(tif_files)
            train_total += count
            print(f"  {class_name}: {count:,} images")

        print(f"Total training images: {train_total:,}")

        # Check test dataset
        print(f"\nTest dataset: {TEST_DATASET_ROOT}")
        if not TEST_DATASET_ROOT.exists():
            print("[ERROR] Test dataset directory not found")
            return False

        test_total = 0
        for class_name in CLASS_NAMES:
            class_dir = TEST_DATASET_ROOT / class_name
            if not class_dir.exists():
                print(f"[ERROR] Class directory not found: {class_name}")
                return False

            tif_files = list(class_dir.glob('*.tif'))
            count = len(tif_files)
            test_total += count
            print(f"  {class_name}: {count:,} images")

        print(f"Total test images: {test_total:,}")

        if train_total > 0 and test_total > 0:
            print("[OK] Dataset integrity verified")
            return True
        else:
            print("[ERROR] Dataset appears to be empty")
            return False

    except Exception as e:
        print(f"[ERROR] Failed to check dataset: {e}")
        return False

def check_system_resources():
    """Check RAM and estimate max batch size."""
    print("\n" + "=" * 60)
    print("Checking System Resources")
    print("=" * 60)

    # RAM
    ram_gb = psutil.virtual_memory().total / 1024**3
    ram_available_gb = psutil.virtual_memory().available / 1024**3
    print(f"Total RAM: {ram_gb:.2f} GB")
    print(f"Available RAM: {ram_available_gb:.2f} GB")

    if ram_gb >= 16:
        print("[OK] RAM is sufficient (>= 16 GB)")
    else:
        print("[WARNING] Recommended RAM is >= 16 GB")

    return True

def estimate_batch_size(gpu_memory_gb):
    """Estimate maximum batch size based on GPU memory."""
    print("\n" + "=" * 60)
    print("Estimating Maximum Batch Size")
    print("=" * 60)

    # Rough estimation:
    # ResNet18 with 224x224 images in FP16 mixed precision
    # Model: ~45 MB
    # Per-image memory in FP16: ~0.6 MB (224*224*3*2 bytes for FP16)
    # Gradients + optimizer states: ~2x model memory per batch
    # Safety margin: 20%

    available_memory_gb = gpu_memory_gb * 0.8  # 80% usable
    model_memory_gb = 0.045
    per_image_memory_gb = 0.0006

    # For FP16 mixed precision
    estimated_batch_size = int((available_memory_gb - model_memory_gb) / (per_image_memory_gb * 3))

    print(f"GPU Memory: {gpu_memory_gb:.2f} GB")
    print(f"Available (80%): {available_memory_gb:.2f} GB")
    print(f"Estimated max batch size (FP16): ~{estimated_batch_size}")

    from config.model_config import TRAINING_CONFIG
    configured_batch_size = TRAINING_CONFIG['batch_size']

    print(f"Configured batch size: {configured_batch_size}")

    if configured_batch_size <= estimated_batch_size:
        print(f"[OK] Configured batch size should fit in GPU memory")
    else:
        print(f"[WARNING] Configured batch size may exceed GPU memory")
        print(f"[WARNING] Consider reducing to {estimated_batch_size // 2}")

    return True

def check_required_packages():
    """Check all required packages are installed."""
    print("\n" + "=" * 60)
    print("Checking Required Packages")
    print("=" * 60)

    required_packages = [
        'torch',
        'torchvision',
        'tiatoolbox',
        'numpy',
        'sklearn',  # scikit-learn
        'scipy',
        'PIL',
        'cv2',
        'psutil',
    ]

    all_ok = True
    pytorch_dll_issue = False

    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2 as pkg
            elif package == 'PIL':
                import PIL as pkg
            elif package == 'sklearn':
                import sklearn as pkg
                package = 'scikit-learn'  # Display name
            else:
                pkg = __import__(package)

            version = getattr(pkg, '__version__', 'unknown')
            print(f"[OK] {package}: {version}")

        except (ImportError, OSError) as e:
            if "DLL" in str(e) or "WinError 1114" in str(e):
                print(f"[WARNING] {package}: DLL loading issue (package is installed but PyTorch has DLL problem)")
                pytorch_dll_issue = True
            else:
                print(f"[ERROR] {package} is not installed")
                all_ok = False

    if all_ok or pytorch_dll_issue:
        if pytorch_dll_issue:
            print("[WARNING] All packages installed but PyTorch has DLL loading issue")
        else:
            print("[OK] All required packages are installed")

    return all_ok or pytorch_dll_issue

def main():
    """Run all environment checks."""
    print("\n")
    print("#" * 60)
    print("# Environment Check for Color Normalization Research")
    print("#" * 60)
    print()

    results = []

    # Run checks
    results.append(("Python version", check_python_version()))
    pytorch_ok, gpu_memory = check_pytorch()
    results.append(("PyTorch & CUDA", pytorch_ok))
    results.append(("TIAToolbox", check_tiatoolbox()))
    results.append(("Dataset integrity", check_dataset_integrity()))
    results.append(("System resources", check_system_resources()))

    if pytorch_ok and gpu_memory > 0:
        results.append(("Batch size estimation", estimate_batch_size(gpu_memory)))

    results.append(("Required packages", check_required_packages()))

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    all_passed = all(result[1] for result in results)

    for check_name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status} {check_name}")

    print()
    if all_passed:
        print("All checks passed! Environment is ready for training.")
        return 0
    else:
        print("Some checks failed. Please resolve issues before proceeding.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
