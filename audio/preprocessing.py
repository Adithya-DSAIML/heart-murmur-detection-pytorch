import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.logging_config import setup_logger

logger = setup_logger(__name__)

def apply_lowpass_filter(audio: np.ndarray, sr: int, cutoff_hz: int, order: int):
    logger.info('Applying low-pass filter. Cutoff: %s Hz', cutoff_hz)
    if cutoff_hz >= int(sr / 2):
        raise ValueError('Cutoff Frequency must be below the nyquist frequency')

    try:
        sos = butter(
            order,
            cutoff_hz,
            btype='lowpass',
            fs=sr,
            output='sos'
        )
        filtered_audio = sosfiltfilt(sos, audio)
        return filtered_audio.astype(np.float32)

    except Exception as e:
        logger.exception('Low-pass filtering failed')
        raise RuntimeError('Low-pass filtering failed') from e