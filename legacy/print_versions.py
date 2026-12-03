"""print_versions.py - prints the software environment for the Methods section (Comment 4)."""
import sys, platform, importlib
pkgs = ["numpy", "pandas", "scipy", "sklearn", "xgboost", "imblearn", "tensorflow", "keras",
        "pydicom", "cv2", "skimage", "SimpleITK", "matplotlib", "seaborn", "joblib"]
print(f"Python {sys.version.split()[0]} on {platform.platform()}")
for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(f"{p:12s} {getattr(m, '__version__', 'unknown')}")
    except ImportError:
        print(f"{p:12s} not installed / not used")
try:
    import tensorflow as tf
    print("GPU:", tf.config.list_physical_devices('GPU'))
except Exception:
    pass
