# Heart Murmur Detection Using PyTorch

An end-to-end deep learning project for classifying heart sound recordings as **murmur** or **non-murmur** using a 1D CNN-LSTM architecture built with PyTorch.

The project combines audio signal processing, MFCC feature extraction, deep learning, model evaluation, and an interactive application for making predictions from uploaded heart sound recordings.

< [**Live Demo – Try the Application**](https://heart-murmur-detection-pytorch.streamlit.app/) >

> **Disclaimer:** This project is intended for educational and research purposes only. It is not a clinically validated diagnostic system and must not be used to make medical decisions.

## Overview

Heart sounds contain acoustic patterns associated with cardiac activity. Heart murmurs are sounds that can occur due to turbulent blood flow within or around the heart.

This project explores the use of deep learning to identify murmur patterns from recorded heart sounds.

The classification pipeline uses:

- Audio loading and preprocessing.
- Butterworth low-pass filtering.
- Mel-Frequency Cepstral Coefficient (MFCC) extraction.
- Training-data-based feature normalization.
- A 1D CNN-LSTM architecture implemented in PyTorch.
- Validation-based classification threshold selection.
- A reusable prediction pipeline.
- Model artifact storage using Hugging Face Hub.
- A Streamlit application for audio upload, waveform visualization, and prediction.
- A FastAPI inference backend.

## Project Objectives

- Explore and preprocess heart sound recordings.
- Extract meaningful audio features using MFCCs.
- Build a deep learning model that learns local and temporal patterns in audio features.
- Combine convolutional and recurrent layers for classification.
- Address class imbalance during model training.
- Evaluate model performance using multiple classification metrics.
- Develop a reusable inference pipeline.
- Deploy an interactive application for making predictions.

## Dataset

### Source

The project uses the Heartbeat Sound dataset available on Kaggle:

[Heartbeat Sound Dataset – Kaggle](https://www.kaggle.com/datasets/abdallahaboelkhair/heartbeat-sound)

The dataset contains labeled heart sound recordings across five categories, along with additional unlabeled recordings.

### Original labeled data distribution

| Category | Recordings |
|---|---:|
| Normal | 351 |
| Murmur | 129 |
| Artifact | 40 |
| Extrahls | 19 |
| Extrastole | 46 |
| **Total** | **585** |

The dataset also contains 247 unlabeled recordings, which are not included in the supervised classification pipeline.

### Binary classification mapping

The original categories are mapped into two classes:

| Original category | Binary label |
|---|---|
| Normal | Non-murmur (0) |
| Extrahls | Non-murmur (0) |
| Extrastole | Non-murmur (0) |
| Murmur | Murmur (1) |
| Artifact | Excluded |

After excluding the artifact category, the classification dataset contains 545 recordings.

| Class | Recordings |
|---|---:|
| Non-murmur | 416 |
| Murmur | 129 |
| **Total** | **545** |

**Important:** The non-murmur class includes recordings categorized as `normal`, `extrahls`, and `extrastole`. It should not be interpreted as a class containing only clinically normal recordings.

### Class imbalance

The dataset contains fewer murmur recordings than non-murmur recordings. To address this imbalance during training, class weights are calculated from the training labels and used with weighted cross-entropy loss.

## Project Workflow

1. Explore and inspect the heart sound recordings.
2. Load and preprocess the audio.
3. Apply low-pass filtering.
4. Extract MFCC features.
5. Split the dataset into training, validation, and test sets.
6. Apply time-stretch augmentation to training recordings.
7. Normalize features using training-set statistics.
8. Train the CNN-LSTM model.
9. Select a classification threshold using validation data.
10. Evaluate the model on the test set.
11. Save the model and preprocessing artifacts.
12. Load the artifacts for inference through the application.

## Audio Preprocessing and Feature Extraction

The model operates on extracted audio features rather than directly on raw waveforms.

### 1. Audio loading

Audio recordings are loaded using Librosa.

| Parameter | Value |
|---|---:|
| Sampling rate | 22,050 Hz |
| Maximum duration | 10 seconds |
| Fixed audio length | 220,500 samples |
| Audio data type | `float32` |

Recordings are resampled to 22,050 Hz and adjusted to a fixed duration of 10 seconds using padding or truncation.

### 2. Low-pass filtering

A fourth-order Butterworth low-pass filter is applied to the audio signal.

| Parameter | Value |
|---|---:|
| Filter type | Butterworth |
| Cutoff frequency | 195 Hz |
| Filter order | 4 |
| Filtering method | Zero-phase filtering |

The implementation uses SciPy's `butter` and `sosfiltfilt` functions.

### 3. MFCC feature extraction

Mel-Frequency Cepstral Coefficients are extracted using Librosa.

MFCCs represent the spectral characteristics of an audio signal using a perceptually motivated frequency scale.

| Parameter | Value |
|---|---:|
| Number of MFCCs | 52 |
| FFT size (`n_fft`) | 2,048 |
| Hop length | 512 |

The resulting feature representation has the shape:

```text
(52, time_frames)
```

The 52 coefficients form the feature channels, while the time dimension represents the sequence of extracted frames.

### 4. Data augmentation

Time-stretch augmentation is applied to training recordings.

Three versions of each training recording are generated:

- Original audio.
- Time-stretched audio at rate `0.9`.
- Time-stretched audio at rate `1.1`.

The augmented recordings are adjusted back to the fixed target length before feature extraction.

Validation and test recordings are not augmented.

This increases the training feature set from 436 original recordings to 1,308 feature samples.

### 5. Feature normalization

MFCC features are normalized using statistics calculated from the augmented training features.

The mean and standard deviation are calculated independently for each MFCC coefficient:

```python
mfcc_mean = X_train.mean(axis=(0, 2), keepdims=True)
mfcc_std = X_train.std(axis=(0, 2), keepdims=True) + 1e-6
```

The normalized features are calculated as:

\[
X_{\text{normalized}} = \frac{X-\mu}{\sigma+\epsilon}
\]

Where:

- \(\mu\) is the mean calculated from the training features.
- \(\sigma\) is the standard deviation calculated from the training features.
- \(\epsilon\) is a small constant added for numerical stability.

The same training-derived statistics are applied to training, validation, and test features.

The normalization values are saved in `normalization.npz` and reused during inference to ensure consistency between training and deployment.

## Dataset Splitting

The dataset is divided into training, validation, and test partitions using stratified splitting.

| Split | Proportion | Original recordings |
|---|---:|---:|
| Training | 80% | 436 |
| Validation | 10% | 54 |
| Testing | 10% | 55 |
| **Total** | **100%** | **545** |

The split uses random state `42`.

Stratification preserves the class proportions across the three partitions. Augmentation is performed only after splitting and only on the training recordings.

## Model Architecture

### 1D CNN-LSTM

The project uses a hybrid **1D Convolutional Neural Network and Long Short-Term Memory network**.

The architecture combines:

- **1D convolutional layers:** Learn local patterns from MFCC sequences.
- **Batch normalization:** Stabilizes intermediate feature representations.
- **ReLU:** Introduces non-linearity.
- **Max pooling:** Reduces the temporal dimension.
- **LSTM:** Learns temporal dependencies in the extracted features.
- **Fully connected layers:** Perform the final binary classification.

### Architecture configuration

| Component | Configuration |
|---|---|
| Input | 52 MFCC channels |
| Convolution block 1 | Conv1D: 52 → 32, kernel size 5, padding 2 |
| Convolution block 2 | Conv1D: 32 → 64, kernel size 5, padding 2 |
| Convolution block 3 | Conv1D: 64 → 64, kernel size 3, padding 1 |
| Convolution blocks | BatchNorm1D, ReLU, MaxPool1D |
| LSTM input size | 64 |
| LSTM hidden size | 32 |
| LSTM batch format | `batch_first=True` |
| Classifier | 32 → 32 → 32 → 2 |
| Dropout | 0.5 and 0.3 |
| Output | Two class logits |

The model contains **46,050 trainable parameters**.

### Forward pass

The input MFCC representation has the shape:

```text
(Batch Size, 52, Time Steps)
```

The forward pass follows these steps:

1. The input passes through three convolutional blocks.
2. Each block applies convolution, batch normalization, ReLU, and max pooling.
3. The output is transposed into the sequence format expected by the LSTM.
4. The LSTM processes the temporal feature sequence.
5. The final time-step output is selected.
6. The selected representation passes through the fully connected classifier.
7. The model returns two logits representing non-murmur and murmur.

### Architecture flow

```text
Input MFCC Features
(Batch, 52, Time)
        |
        v
Conv1D (52 -> 32)
BatchNorm + ReLU
MaxPool1D
        |
        v
Conv1D (32 -> 64)
BatchNorm + ReLU
MaxPool1D
        |
        v
Conv1D (64 -> 64)
BatchNorm + ReLU
MaxPool1D
        |
        v
Transpose
(Batch, Reduced Time, 64)
        |
        v
LSTM
Input Size: 64
Hidden Size: 32
        |
        v
Last Time Step
        |
        v
Linear (32 -> 32)
ReLU + Dropout (0.5)
        |
        v
Linear (32 -> 32)
ReLU + Dropout (0.3)
        |
        v
Linear (32 -> 2)
        |
        v
Classification Logits
        |
        v
Softmax
        |
        v
Non-murmur / Murmur
```

## Model Training

The model is trained using PyTorch with weighted cross-entropy loss to account for class imbalance.

### Training configuration

| Hyperparameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Batch size | 8 |
| Maximum epochs | 150 |
| Early stopping patience | 40 |
| Loss function | Weighted Cross Entropy |
| Learning rate scheduler | ReduceLROnPlateau |
| Scheduler mode | Minimize validation loss |
| Scheduler factor | 0.3 |
| Scheduler patience | 5 |
| Minimum learning rate | 0.0000001 |

Class weights are calculated from the augmented training labels and supplied to the weighted cross-entropy loss.

The model checkpoint is saved whenever validation loss improves. The learning rate scheduler adjusts the learning rate based on validation loss.

Early stopping is used to stop training when validation loss does not improve for the configured patience period.

In the recorded notebook run, training stopped early at **epoch 102**.

## Model Evaluation

The model is evaluated using classification metrics that provide a more complete picture of performance than accuracy alone.

The notebook evaluates:

- Accuracy.
- Balanced accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Matthews Correlation Coefficient (MCC).
- ROC-AUC.
- Confusion matrix.

### Classification threshold selection

Instead of relying on the default probability threshold of `0.5`, the project selects a threshold using the validation set.

The precision-recall curve is calculated using validation predictions, and the threshold that produces the highest validation F1-score is selected.

**Selected threshold: `0.8596`**

The resulting threshold is applied to the murmur probability during test evaluation and inference.

The prediction rule is:

\[
\hat{y} =
\begin{cases}
1, & P(\text{murmur}) \geq \tau \\
0, & P(\text{murmur}) < \tau
\end{cases}
\]

Here, \(\tau\) represents the classification threshold selected using validation data.

### Test results

The following results are from the notebook's test evaluation using the validation-selected threshold.

| Metric | Result |
|---|---:|
| Accuracy | 0.9273 |
| Balanced Accuracy | 0.8727 |
| Macro F1-score | 0.8934 |
| Matthews Correlation Coefficient | 0.7917 |
| ROC-AUC | 0.9560 |

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Non-murmur | 0.9318 | 0.9762 | 0.9535 | 42 |
| Murmur | 0.9091 | 0.7692 | 0.8333 | 13 |
| **Macro average** | **0.9205** | **0.8727** | **0.8934** | **55** |

### Confusion matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Non-murmur | Murmur |
|---|---:|---:|
| Non-murmur | 41 | 1 |
| Murmur | 3 | 10 |

The model correctly classified 51 out of 55 test recordings in this evaluation.

**Evaluation note:** The notebook's test data was reused during experimentation. Therefore, these results should be considered exploratory rather than an independent estimate of generalization performance. A new, untouched test set and evaluation on a larger, more diverse dataset are required for a stronger assessment.

## Model Artifacts

The trained model and preprocessing artifacts are stored separately from the application code.

The artifacts are hosted on Hugging Face:

[**Iamokay/heartbeat-murmur-classifier**](https://huggingface.co/Iamokay/heartbeat-murmur-classifier)

| File | Purpose |
|---|---|
| `best_model.pth` | Trained PyTorch model state dictionary |
| `metadata.json` | Model classes, audio preprocessing parameters, MFCC configuration, and classification threshold |
| `normalization.npz` | Training-derived MFCC mean and standard deviation |

The inference pipeline checks for local artifacts first. If they are unavailable, it downloads them from Hugging Face using `huggingface_hub`.

## Inference Pipeline

The prediction pipeline is implemented in `prediction/predictor.py`.

It performs the following operations:

1. Load the audio recording.
2. Resample and adjust the recording to the configured duration.
3. Apply low-pass filtering.
4. Extract MFCC features.
5. Normalize the features using the saved training statistics.
6. Convert the features into a PyTorch tensor.
7. Run model inference.
8. Apply softmax to obtain class probabilities.
9. Compare the murmur probability against the configured threshold.
10. Return the prediction result.

The prediction output contains the predicted class, murmur probability, class probabilities, and threshold.

Example output structure:

```python
{
    "predicted_class": "murmur",
    "murmur_probability": 0.89,
    "probabilities": {
        "normal": 0.11,
        "murmur": 0.89
    },
    "threshold": 0.8596372
}
```

The values above illustrate the output structure and are not a prediction for a particular recording.

## Application

The project includes a Streamlit application and a FastAPI inference backend.

### Live Demo

Try the deployed application:

[**Heart Murmur Detection – Live Streamlit App**](https://heart-murmur-detection-pytorch.streamlit.app/)

The application is hosted on Streamlit Community Cloud. Its availability to everyone depends on the app's sharing setting. For unrestricted access, the app must be set to **public** in Streamlit Community Cloud.

### Streamlit application

The Streamlit interface allows users to:

1. Upload a WAV heart sound recording.
2. Listen to the uploaded recording.
3. Visualize the audio waveform.
4. Run murmur classification.
5. View the predicted class.
6. View the murmur probability and classification threshold.

Run the application locally:

```bash
uv run streamlit run app.py
```

### FastAPI backend

The project also includes a FastAPI backend for audio prediction.

Start the API locally:

```bash
uv run uvicorn src.api.main:app --reload
```

Available endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Check API and model availability |
| `/predict` | POST | Submit an audio recording for prediction |

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

The prediction endpoint accepts an audio file and returns the prediction result.

## Project Structure

The project is organized into separate modules for audio processing, model definition, prediction, visualization, and application functionality.

```text
heart-murmur-detection-pytorch/
│
├── audio/
│   ├── __init__.py
│   ├── loader.py
│   ├── preprocessing.py
│   └── features.py
│
├── notebook/
│   └── heart-murmur-project.ipynb
│
├── prediction/
│   ├── __init__.py
│   └── predictor.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── logging_config.py
│   ├── model.py
│   ├── artifacts.py
│   └── api/
│       ├── __init__.py
│       └── main.py
│
├── visualization/
│   ├── __init__.py
│   └── waveform.py
│
├── app.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.12 or later.
- Git.
- uv.

### 1. Clone the repository

```bash
git clone https://github.com/Adithya-DSAIML/heart-murmur-detection-pytorch.git

cd heart-murmur-detection-pytorch
```

### 2. Install dependencies

The project uses `uv` for dependency and environment management.

```bash
uv sync
```

### 3. Configure environment variables

The project uses Hugging Face Hub to retrieve model artifacts.

The repository ID is:

```text
HF_REPO_ID=Iamokay/heartbeat-murmur-classifier
```

If the Hugging Face repository is private, configure an access token:

```text
HF_TOKEN=your_huggingface_token
```

Create a `.env` file based on `.env.example`.

Do not commit `.env` or other secret files to GitHub. If the model repository is public, a token may not be required.

### 4. Run the Streamlit application

```bash
uv run streamlit run app.py
```

## Deployment

The Streamlit application is deployed using **Streamlit Community Cloud**.

The model artifacts are hosted separately on Hugging Face, so the model checkpoint files do not need to be committed to the GitHub repository.

If the Hugging Face repository is private, configure the required token through Streamlit Community Cloud's application secrets.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep learning model implementation and inference |
| Librosa | Audio loading and MFCC feature extraction |
| NumPy | Numerical computation and feature normalization |
| SciPy | Digital signal filtering |
| Pandas | Dataset organization and manipulation |
| Scikit-learn | Data splitting and evaluation metrics |
| Matplotlib | Waveform and training visualization |
| Seaborn | Evaluation visualizations |
| FastAPI | Prediction API |
| Uvicorn | ASGI server |
| Streamlit | Interactive application |
| Hugging Face Hub | Model artifact hosting |
| uv | Dependency and environment management |
| Git and GitHub | Version control and source code hosting |

## Challenges and Engineering Decisions

### 1. Handling variable-length audio

Audio recordings can have different durations and lengths. Resampling and adjusting them to a fixed target duration ensures consistent input dimensions.

### 2. Consistent feature normalization

Normalization statistics are calculated from training data and saved separately. The same statistics are reused during inference to maintain consistency between training and deployment.

### 3. Combining convolutional and recurrent layers

Convolutional layers learn local patterns from MFCC sequences, while the LSTM models temporal relationships. This provides a hybrid approach to audio feature learning.

### 4. Handling class imbalance

The dataset contains fewer murmur recordings than non-murmur recordings. Weighted cross-entropy loss is used to account for the class distribution during training.

### 5. Classification threshold selection

The classification threshold is selected using validation data rather than assuming that 0.5 is always the appropriate decision boundary. The selected threshold is stored in the model metadata and reused during inference.

### 6. Model artifact management

The checkpoint, metadata, and normalization statistics are stored separately. Hugging Face Hub provides a centralized location for retrieving these files during inference.

### 7. Separating application components

Audio processing, model architecture, inference, visualization, and API functionality are organized into separate modules. This makes the prediction pipeline reusable across application interfaces.

## Limitations and Responsible Use

This project has several limitations:

- The model is trained on a particular publicly available dataset and may not generalize to recordings collected using different devices or under different conditions.
- The original dataset has class imbalance.
- The non-murmur class includes extra heart sounds and extrastole recordings, so it should not be interpreted as a definitive normal-heart classification.
- The recorded test results are exploratory because test data was reused during experimentation.
- The test set is relatively small.
- The model has not been clinically validated.
- Performance on independent clinical populations has not been established.

**This project must not be used for medical diagnosis, treatment decisions, or as a substitute for professional medical evaluation.**

## Future Improvements

Potential directions for further development include:

- Evaluate the model on a completely untouched test dataset.
- Improve generalization using larger and more diverse datasets.
- Investigate additional class imbalance handling techniques.
- Perform systematic hyperparameter optimization.
- Compare CNN-LSTM with alternative audio classification architectures.
- Investigate attention mechanisms for temporal feature learning.
- Add model interpretability and explainability techniques.
- Evaluate sensitivity to recording noise and different recording devices.
- Improve model calibration and assess threshold stability across datasets.
- Improve deployment reliability and model monitoring.

These are proposed improvements and should not be interpreted as completed functionality.

## Author

**Adithya Anand**

- GitHub: [Adithya-DSAIML](https://github.com/Adithya-DSAIML)
- LinkedIn: [Connect with me on LinkedIn](https://www.linkedin.com/in/adithyanand/)

## Acknowledgements

- Dataset: [Heartbeat Sound Dataset – Kaggle](https://www.kaggle.com/datasets/abdallahaboelkhair/heartbeat-sound)
- Model artifacts: [Hugging Face – Iamokay/heartbeat-murmur-classifier](https://huggingface.co/Iamokay/heartbeat-murmur-classifier)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Librosa Documentation](https://librosa.org/doc/latest/index.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
