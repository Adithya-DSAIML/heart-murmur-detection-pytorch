import json
import torch
import numpy as np

from pathlib import Path
from huggingface_hub import hf_hub_download

from src.config import MODEL_PATH, METADATA_PATH, NORMALIZATION_PATH, HF_REPO_ID, HF_TOKEN

from src.model import HeartCNNLSTM
from src.logging_config import setup_logger

logger = setup_logger(__name__)

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device('mps')

    if torch.cuda.is_available():
        return torch.device('cuda')

    return torch.device('cpu')

def get_artifact_path(local_path: Path | str) -> Path:
    local_path = Path(local_path)

    if local_path.exists():
        logger.info('Using Local artifact %s', local_path.name)
        return local_path

    logger.info('Downloading %s from HF.', local_path.name)
    downloaded_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=local_path.name,
        token = HF_TOKEN
    )

    return Path(downloaded_path)


def load_model_artifacts():
    logger.info('Loading model artifacts')

    try:
        device = get_device()

        metadata_path = get_artifact_path(METADATA_PATH)
        normalization_path = get_artifact_path(NORMALIZATION_PATH)

        with open(metadata_path, 'r', encoding='utf-8') as file:
            metadata = json.load(file)

        with np.load(normalization_path) as normalization:
            mean = normalization['mean'].astype(np.float32)
            std = normalization['std'].astype(np.float32)

        model = HeartCNNLSTM(num_classes=len(metadata['classes']), N_MFCC=metadata['n_mfcc'])

        model_path = get_artifact_path(MODEL_PATH)

        checkpoint = torch.load(model_path, map_location=device, weights_only=True)

        model.load_state_dict(checkpoint)

        model = model.to(device)

        model.eval()

        logger.info("Model artifacts loaded successfully")
        logger.info("Using device: %s", device)

        return model, metadata, mean, std, device

    except Exception:
        logger.exception("Failed to load model artifacts")
        raise