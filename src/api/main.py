from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from pydantic import BaseModel

from src.artifacts import load_model_artifacts
from prediction.predictor import predict
from src.logging_config import setup_logger


logger = setup_logger(__name__)

class PredictedResponse(BaseModel):
    predicted_class: str
    murmur_probability: float
    probabilities: dict[str, float]
    threshold: float

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info('Starting Heart Murmur detection API')

    model, metadata, mean, std, device = load_model_artifacts()

    app.state.model = model
    app.state.metadata = metadata
    app.state.mean = mean
    app.state.std = std
    app.state.device = device

    logger.info('API startup completed')

    yield

    logger.info("Shutting down Heart Murmur Detection API")

app = FastAPI(
    title='Heart Murmur Detection API',
    description='Experimental heart sound murmur classification API.',
    version='1.0.0',
    lifespan=lifespan
)

@app.get('/health')
def health_check(request: Request):
    model_loaded = hasattr(request.app.state,'model')
    return {
        'status' : 'healthy',
        'model_loaded' : model_loaded
    }


@app.post('/predict', response_model=PredictedResponse)
def predict_audio(
    request: Request,
    file: UploadFile = File(...)):
    try:
        if Path(file.filename or "").suffix.lower() != '.wav':
            raise HTTPException(
                status_code=400,
                detail='Only WAV audio files are supported'
            )
        file.file.seek(0,2)

        if file.file.tell() == 0:
            raise HTTPException(
                status_code=400,
                detail='Audio files cannot be empty'
            )

        file.file.seek(0)

        result = predict(
            file.file,
            model = request.app.state.model,
            metadata=request.app.state.metadata,
            mean=request.app.state.mean,
            std=request.app.state.std,
            device=request.app.state.device
        )

        logger.info('Prediction request completed successfully')

        return PredictedResponse(**result)

    except HTTPException:
        raise

    except Exception as e:
        logger.exception('Prediction request failed')
        raise HTTPException(
            status_code=500,
            detail='Prediction Failed'
        ) from e

    finally:
        file.file.close()