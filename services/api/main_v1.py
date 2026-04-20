from fastapi import FastAPI, UploadFile, File, HTTPException
import mlflow.onnx
import onnxruntime as ort
import numpy as np
import os
from schemas import AnomalyResponse
from utils import preprocess_image
from prometheus_client import make_asgi_app, Gauge
from evidently.metrics import ColumnDriftMetric
from evidently.report import Report

app = FastAPI(title="MVTec Anomaly Detection API")

# --- CONFIGURATION ---
# "mlflow_server" matches the service name in docker-compose
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow_server:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "anomaly_detector_model")

mlflow.set_tracking_uri(MLFLOW_URI)

# Global inference session
session = None

@app.on_event("startup")
async def load_model():
    """
    On startup, the API reaches out to MLflow to download 
    the model weights currently tagged as 'Production'.
    """
    global session
    try:
        print(f"Connecting to MLflow at {MLFLOW_URI}...")
        client = mlflow.tracking.MlflowClient()
        
        # 1. Find the latest version in the "Production" stage
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        
        if not versions:
            print(f"Warning: No 'Production' version found for {MODEL_NAME}. Falling back to 'None'.")
            versions = client.get_latest_versions(MODEL_NAME, stages=["None"])
            
        if not versions:
            raise RuntimeError(f"No versions of {MODEL_NAME} found in MLflow.")

        # 2. Download the artifact folder
        model_uri = f"models:/{MODEL_NAME}/{versions[0].current_stage}"
        local_path = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
        
        # 3. Initialize ONNX Runtime
        onnx_file = os.path.join(local_path, "model.onnx")
        session = ort.InferenceSession(onnx_file)
        print(f"Successfully loaded {MODEL_NAME} version {versions[0].version}")

    except Exception as e:
        print(f"Critical Error: Could not load model from MLflow: {e}")
        # In production, you might want to exit here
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
        mse_score = np.mean((input_tensor - reconstruction) ** 2)
        
        # Threshold: Usually 0.01 - 0.05 for bottle data
        # TIP: You could also fetch this threshold from MLflow tags!
        is_anomaly = bool(mse_score > 0.02)

        return AnomalyResponse(
            is_anomaly=is_anomaly,
            anomaly_score=float(mse_score)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.get("/health")
def health_check():
    return {
        "status": "healthy" if session else "degraded",
        "mlflow_connected": MLFLOW_URI,
        "model_loaded": session is not None
    }