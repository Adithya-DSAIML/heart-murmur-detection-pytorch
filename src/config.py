import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.pth"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
NORMALIZATION_PATH = ARTIFACTS_DIR / "normalization.npz"

LOGS_DIR = PROJECT_ROOT / "logs"

load_dotenv(PROJECT_ROOT / ".env")

HF_REPO_ID = os.getenv("HF_REPO_ID", "Iamokay/heartbeat-murmur-classifier")

HF_TOKEN = os.getenv("HF_TOKEN")

APP_ENV = os.getenv('APP_ENV', 'development')

LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()



