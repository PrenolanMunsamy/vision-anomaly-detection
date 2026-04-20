import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import mlflow
import mlflow.onnx
from mlflow.models import infer_signature
from sklearn.metrics import roc_auc_score
import onnx
import onnxruntime as ort
import numpy as np
import io
import os

# --- 1. MLFLOW CONNECTIVITY ---
# When running in Docker Compose, this will be http://mlflow_server:5000
# When running locally, it defaults to http://127.0.0.1:5000
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("MVTec_Anomaly_Detection_Final")

# --- 2. PATHS & CONFIG ---
# Inside Docker, we usually mount data to /app/data
# Locally, we use the relative path logic
if os.path.exists("/app/data"):
    BASE_DIR = Path("/app")
else:
    BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "bottle"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

CONFIG = {
    "img_size": 256,
    "batch_size": 16,
    "epochs": 20,
    "lr": 2e-4,
    "latent_dim": 100,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

# --- 3. MODEL ---
class AdvancedAnomalyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        )
        self.flatten = nn.Flatten()
        self.fc_bn = nn.Linear(256 * 16 * 16, CONFIG["latent_dim"])
        self.fc_up = nn.Linear(CONFIG["latent_dim"], 256 * 16 * 16)

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder_conv(x)
        x = self.flatten(x)
        x = self.fc_bn(x)
        x = self.fc_up(x)
        x = x.view(-1, 256, 16, 16)
        return self.decoder_conv(x)


# --- 4. DATALOADERS ---
def get_dataloaders():
    train_transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
        transforms.ToTensor(),
    ])

    train_ds = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
    test_ds = datasets.ImageFolder(root=TEST_DIR, transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    return train_loader, test_loader


# --- 5. EXPORT TO ONNX ---
def export_to_onnx(model: nn.Module, img_size: int) -> onnx.ModelProto:
    model.cpu()
    model.eval()

    dummy_input = torch.randn(1, 3, img_size, img_size)
    buffer = io.BytesIO()

    torch.onnx.export(
        model,
        dummy_input,
        buffer,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"},
        }
    )

    buffer.seek(0)
    onnx_model = onnx.load_from_string(buffer.read())
    onnx.checker.check_model(onnx_model)
    return onnx_model


# --- 6. TRAINING ---
def run_training():
    print(f"Tracking to MLflow at: {TRACKING_URI}")
    train_loader, test_loader = get_dataloaders()
    model = AdvancedAnomalyDetector().to(CONFIG["device"])
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])

    l1_crit = nn.L1Loss()
    mse_crit = nn.MSELoss()

    with mlflow.start_run():
        # Log all config parameters at once
        mlflow.log_params(CONFIG)

        # --- TRAINING LOOP ---
        model.train()
        for epoch in range(CONFIG["epochs"]):
            total_loss = 0
            for batch, _ in train_loader:
                batch = batch.to(CONFIG["device"])
                recon = model(batch)

                loss = 0.5 * mse_crit(recon, batch) + 0.5 * l1_crit(recon, batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            if epoch % 5 == 0 or epoch == CONFIG["epochs"] - 1:
                print(f"Epoch {epoch} | Loss: {avg_loss:.4f}")

        # --- EVALUATION LOOP ---
        model.eval()
        scores, y_true = [], []

        with torch.no_grad():
            for img, label_idx in test_loader:
                img = img.to(CONFIG["device"])
                recon = model(img)

                mse = torch.mean((img - recon) ** 2).item()
                scores.append(mse)

                class_name = test_loader.dataset.classes[label_idx]
                is_anomaly = 0 if class_name == "good" else 1
                y_true.append(is_anomaly)

        auc = roc_auc_score(y_true, scores)
        mlflow.log_metric("final_test_auc", auc)
        print(f"\nFinal Test AUC: {auc:.4f}")

        # --- ONNX EXPORT & MLFLOW LOGGING ---
        onnx_model = export_to_onnx(model, CONFIG["img_size"])

        # Create signature
        dummy_np = np.random.randn(2, 3, CONFIG["img_size"], CONFIG["img_size"]).astype(np.float32)
        session = ort.InferenceSession(onnx_model.SerializeToString())
        onnx_output = session.run(None, {"input": dummy_np})[0]
        signature = infer_signature(dummy_np, onnx_output)

        # Log the model to the registry
        mlflow.onnx.log_model(
            onnx_model=onnx_model,
            artifact_path="anomaly_detector_model",
            registered_model_name="anomaly_detector_model", # Automatically registers it
            signature=signature,
            input_example=dummy_np,
        )
        print("Model training complete and logged to MLflow.")


if __name__ == "__main__":
    if not DATA_DIR.exists():
        print(f"Error: Data directory not found at {DATA_DIR}")
    else:
        run_training()