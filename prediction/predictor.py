import numpy as np
import torch
from pathlib import Path
from typing import BinaryIO

from audio.loader import load_audio
from audio.preprocessing import apply_lowpass_filter
from audio.features import extract_and_normalize_mfcc_features

from src.logging_config import setup_logger

logger = setup_logger(__name__)

def predict(file_path: str | Path | BinaryIO, model: torch.nn.Module, metadata: dict, mean: np.ndarray, std: np.ndarray, device: torch.device) -> dict:
    logger.info('Starting Murmur prediction')
    try:
        sr = metadata['sample_rate']
        max_duration = metadata['max_duration']
        cutoff_hz=metadata['lowpass_filter']['cutoff_hz']
        order = metadata['lowpass_filter']['order']
        n_fft = metadata['n_fft']
        n_mfcc = metadata ['n_mfcc']
        hop_length = metadata['hop_length']

        audio = extract_and_normalize_mfcc_features(apply_lowpass_filter(
            load_audio(file_path, sr, max_duration), 
            sr=sr, 
            cutoff_hz=cutoff_hz,
            order = order
            ),
            sr = sr,
            n_fft = n_fft,
            n_mfcc = n_mfcc,
            hop_length = hop_length,
            mean = mean,
            std = std
        )

        inputs = torch.tensor(audio, dtype=torch.float32)
        inputs = inputs.unsqueeze(0).to(device)

        model.eval()
        with torch.inference_mode():
            logits = model(inputs)
            probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        classes = metadata['classes']

        murmur_index = [index for index, label in enumerate(classes) if label.lower() == 'murmur'][0]

        non_murmur_index = 1 - murmur_index

        murmur_probability = float(probabilities[murmur_index])

        threshold = float(metadata['threshold'])

        predicted_index = (murmur_index if murmur_probability >= threshold else non_murmur_index)

        predicted_class = classes[predicted_index]

        result = {
            'predicted_class' : predicted_class,
            'murmur_probability' : murmur_probability,
            'probabilities' : {
                label : float(probability)
                for label, probability in zip(classes, probabilities)
                },
                'threshold' : threshold
                }

        logger.info("Prediction completed: %s (murmur probability: %.4f)", predicted_class, murmur_probability)

        return result

    except Exception:
        logger.exception("Murmur prediction failed")
        raise