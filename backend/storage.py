from pathlib import Path

# 1. Find the root directory of your project.
# __file__ is the current file (storage.py)
# .resolve() makes it an absolute path
# .parents[1] goes up two levels (from backend/storage.py -> backend/ -> project_root/)
ROOT = Path(__file__).resolve().parents[1]

# 2. Define the 'data' and 'models' directories
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# 3. Create these directories if they don't already exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# 4. Helper function to get a full path to a file in 'data'
def data_path(name: str) -> str:
    # Example: data_path("file.csv") returns "/path/to/project/data/file.csv"
    return str(DATA_DIR / name)

# 5. Helper function to get a full path to a file in 'models'
def model_path(name: str) -> str:
    # Example: model_path("model.joblib") returns "/path/to/project/models/model.joblib"
    return str(MODELS_DIR / name)
