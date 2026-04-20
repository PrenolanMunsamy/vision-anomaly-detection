import mlflow.onnx
import onnxruntime as ort
from PIL import Image
import io
import numpy as np

def get_production_model_path(model_name: str):
    """
    Fetches the URI of the model version currently tagged as 'Production'.
    """
    # Point to your MLflow Tracking Server
    # mlflow.set_tracking_uri("http://localhost:5000") 
    
    client = mlflow.tracking.MlflowClient()
    latest_version = client.get_latest_versions(model_name, stages=["Production"])
    
    if not latest_version:
        # Fallback to 'None' stage if Production isn't set yet
        latest_version = client.get_latest_versions(model_name, stages=["None"])
        
    return mlflow.artifacts.download_artifacts(artifact_uri=latest_version[0].source)

def load_onnx_session(model_local_path: str):
    return ort.InferenceSession(model_local_path)

def preprocess_image(image_bytes: bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((256, 256))
    img_array = np.array(img).astype(np.float32) / 255.0
    img_array = np.transpose(img_array, (2, 0, 1))
    return np.expand_dims(img_array, axis=0)