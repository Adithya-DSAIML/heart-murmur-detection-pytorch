import librosa
import numpy as np

from src.logging_config import setup_logger


logger = setup_logger(__name__)

def extract_and_normalize_mfcc_features(audio, sr: int, n_mfcc: int, n_fft: int, hop_length: int, mean: np.ndarray, std: np.ndarray):
    logger.info('Extracting MFCC features')
    try:
        mfccs = librosa.feature.mfcc(
            y=audio,
            n_mfcc=n_mfcc,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length
        )
        mfccs = mfccs.astype(np.float32)

    except Exception as e:
        logger.exception('MFCC extracttion failed')
        raise RuntimeError('MFCC extracttion failed') from e

    if mfccs.ndim != 2:
        raise ValueError("Expected MFCC input with shape (n_mfcc, time_frames).")

    mfccs = mfccs[np.newaxis,:, :]

    normalized = (mfccs - mean) / std

    return normalized[0].astype(np.float32)

    