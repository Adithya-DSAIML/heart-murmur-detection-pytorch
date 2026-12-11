import librosa
import numpy as np
from pathlib import Path
from typing import BinaryIO

from src.logging_config import setup_logger

logger = setup_logger(__name__)

def load_audio(file_path: str | Path | BinaryIO, sr: int, max_duration: float):

    logger.info("Loading audio file: %s", file_path)
    try:
        if hasattr(file_path, "seek"):
            file_path.seek(0)
        audio, _ = librosa.load(file_path, sr=sr, duration=max_duration)
        target_length = int(sr*max_duration)
        audio = librosa.util.fix_length(audio, size=target_length).astype(np.float32)
        logger.info('Audio loaded successfully %s', audio.shape)
        return audio
    except Exception as e:
        logger.exception('Failed to load the audio file.')
        raise RuntimeError('Invalid or Corrupted Audio file') from e