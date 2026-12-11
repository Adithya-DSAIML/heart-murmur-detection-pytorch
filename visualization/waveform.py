import matplotlib.pyplot as plt
from pathlib import Path
import librosa
from src.logging_config import setup_logger
from typing import BinaryIO
import librosa.display


logger = setup_logger(__name__)

def show_waveform(file_path: str | Path | BinaryIO, sr:int):

    if hasattr(file_path,'seek'):
        file_path.seek(0)

    logger.info("Loading audio for waveform visualization: %s", file_path)

    try:
        audio, loaded_sr = librosa.load(file_path, sr=sr)
    except Exception as e:
        logger.exception("Failed to load audio for waveform visualization")
        raise RuntimeError("Unable to load audio for waveform visualization") from e
    
    logger.info("Generating waveform visualization")


    fig, ax = plt.subplots(figsize=(12,6))
    librosa.display.waveshow(y=audio, sr=loaded_sr, ax=ax)
    ax.set_title('Audio Waveform')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Amplitude')
    fig.tight_layout()
    
    return fig