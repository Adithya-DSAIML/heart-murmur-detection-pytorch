import io
import os
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Heart Murmur Detection",
    page_icon="🫀",
    layout="centered"
)

try:
    hf_token = st.secrets.get("HF_TOKEN")
except Exception:
    hf_token = None

if hf_token:
    os.environ["HF_TOKEN"] = str(hf_token)

from src.artifacts import load_model_artifacts
from prediction.predictor import predict
from visualization.waveform import show_waveform
from src.logging_config import setup_logger

logger = setup_logger(__name__)


@st.cache_resource
def get_model_artifacts():
    return load_model_artifacts()


if "prediction" not in st.session_state:
    st.session_state["prediction"] = None


def clear_prediction():
    st.session_state["prediction"] = None


try:
    with st.spinner("Loading heart murmur detection model..."):
        model, metadata, mean, std, device = get_model_artifacts()

except Exception:
    logger.exception("Failed to load model artifacts")
    st.error("Unable to load the prediction model.")
    st.stop()


st.title("🫀 Heart Murmur Detection")
st.write("Upload a heart sound recording to detect a murmur.")
st.caption(
    "Experimental classification tool. "
    "This application is not intended for clinical diagnosis."
)

uploaded_file = st.file_uploader(
    "Upload a heart sound recording",
    type=["wav"],
    on_change=clear_prediction
)

if uploaded_file is not None:
    audio_bytes = uploaded_file.getvalue()

    st.success(f"Uploaded: {uploaded_file.name}")

    st.subheader("Audio Recording")
    st.audio(audio_bytes, format="audio/wav")

    st.subheader("Waveform")

    try:
        fig = show_waveform(io.BytesIO(audio_bytes), sr=None)
        st.pyplot(fig)
        plt.close(fig)

    except Exception:
        logger.exception("Failed to generate waveform")
        st.error("Unable to generate waveform.")

    if st.button("Predict Murmur", use_container_width=True):
        try:
            st.session_state["prediction"] = None

            logger.info(
                "Prediction requested for file: %s",
                uploaded_file.name
            )

            with st.spinner("Analyzing heart sound..."):
                result = predict(
                    file_path=io.BytesIO(audio_bytes),
                    model=model,
                    metadata=metadata,
                    mean=mean,
                    std=std,
                    device=device
                )

            st.session_state["prediction"] = result

            logger.info("Prediction completed successfully")

        except Exception:
            logger.exception("Prediction failed")
            st.error("Unable to process the audio file.")

    result = st.session_state["prediction"]

    if result is not None:
        st.subheader("Prediction Result")

        predicted_class = result["predicted_class"]
        murmur_probability = result["murmur_probability"]
        probabilities = result["probabilities"]
        threshold = result["threshold"]

        if predicted_class.lower() == "murmur":
            st.warning("Prediction: Murmur")
        else:
            st.success("Prediction: Non-Murmur")

        st.metric(
            "Murmur Probability",
            f"{murmur_probability:.2%}"
        )

        st.progress(murmur_probability)

        col1, col2 = st.columns(2)

        col1.metric(
            "Non-murmur",
            f"{probabilities['normal']:.2%}"
        )

        col2.metric(
            "Murmur",
            f"{probabilities['murmur']:.2%}"
        )

        st.metric(
            "Classification Threshold",
            f"{threshold:.2%}"
        )

        st.caption(
            "Predictions are experimental and should not be used "
            "as a substitute for medical evaluation."
        )

else:
    st.info("Please upload a WAV recording.")