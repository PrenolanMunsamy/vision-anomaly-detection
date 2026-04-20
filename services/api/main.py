from fastapi import FastAPI, UploadFile, File, HTTPException
import mlflow.onnx
import onnxruntime as ort
import numpy as np
import os
from schemas import AnomalyResponse
from utils import preprocess_image

# Monitoring Imports
from prometheus_client import make_asgi_app, Gauge, Counter
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="MVTec Anomaly Detection API")

# --- MONITORING SETUP ---
# We create a Gauge to track the reconstruction error (MSE)
# This allows us to see if the model's error is drifting over time
ANOMALY_SCORE_GAUGE = Gauge(
    "model_reconstruction_error", 
    "Mean Squared Error of the autoencoder reconstruction",
    ["model_version"] # Labeling by version helps compare model performance
)

# Counter for total predictions and anomalies found
PREDICTION_COUNT = Gauge("model_predictions_total", "Total number of images processed")
ANOMALY_COUNT = Gauge("model_anomalies_total", "Total number of anomalies detected")

# --- CONFIGURATION ---
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow_server:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "anomaly_detector_model")

mlflow.set_tracking_uri(MLFLOW_URI)

session = None
current_version = "unknown"

@app.on_event("startup")
async def load_model():
    global session, current_version
    try:
        print(f"Connecting to MLflow at {MLFLOW_URI}...")
        client = mlflow.tracking.MlflowClient()
        
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        if not versions:
            versions = client.get_latest_versions(MODEL_NAME, stages=["None"])
            
        if not versions:
            raise RuntimeError(f"No versions of {MODEL_NAME} found.")

        current_version = versions[0].version
        model_uri = f"models:/{MODEL_NAME}/{versions[0].current_stage}"
        local_path = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
        
        onnx_file = os.path.join(local_path, "model.onnx")
        session = ort.InferenceSession(onnx_file)
        print(f"Successfully loaded {MODEL_NAME} version {current_version}")

    except Exception as e:
        print(f"Critical Error: {e}")
        session = None

@app.post("/predict", response_model=AnomalyResponse)
async def predict(file: UploadFile = File(...)):
    if session is None:
        raise HTTPException(status_code=503, detail="Model session not initialized.")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        # 1. Preprocess
        image_bytes = await file.read()
        input_tensor = preprocess_image(image_bytes)

        # 2. Inference
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: input_tensor})
        reconstruction = outputs[0]

        # 3. Calculate Anomaly Score (MSE)
        mse_score = float(np.mean((input_tensor - reconstruction) ** 2))
        
        # 4. UPDATE MONITORING METRICS
        # We label the metric with the specific model version running
        ANOMALY_SCORE_GAUGE.labels(model_version=current_version).set(mse_score)
        PREDICTION_COUNT.inc() # Increment total count
        
        is_anomaly = bool(mse_score > 0.02)
        if is_anomaly:
            ANOMALY_COUNT.inc() # Increment anomaly count

        return AnomalyResponse(
            is_anomaly=is_anomaly,
            anomaly_score=mse_score
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

# --- METRICS ENDPOINT ---
# This creates a separate sub-app that Prometheus calls to "scrape" data
#metrics_app = make_asgi_app()
#app.mount("/metrics", metrics_app)

@app.get("/health")
def health_check():
    return {
        "status": "healthy" if session else "degraded",
        "model_version": current_version,
        "model_loaded": session is not None
    }

Instrumentator().instrument(app).expose(app)