# MVTec Anomaly Detection System: Production-Grade MLOps Pipeline

## 🛠️ Overview
This project is an end-to-end, containerized **Computer Vision** solution designed to detect manufacturing defects in real-time. By leveraging an Autoencoder architecture, the system identifies anomalies by calculating reconstruction error (MSE) between input images and their "ideal" state.

Beyond the model, this repository demonstrates a full **MLOps lifecycle**, including automated model versioning, real-time metric scraping, and interactive performance monitoring.

## 🏗️ System Architecture
The system is built as a microservices ecosystem using **Docker Compose**:

* **Inference API (FastAPI & ONNX):** High-performance prediction service using ONNX Runtime for sub-millisecond inference.
* **Model Registry (MLflow):** Centralized tracking of model versions, artifacts, and hyperparameters.
* **Monitoring (Prometheus):** Time-series database that scrapes the API for model health and anomaly scores.
* **Visualization (Grafana):** Real-time dashboard for tracking reconstruction error drift and defect rates.
* **Training Service:** Automated pipeline to train and register new model versions without downtime.

## 🚀 Key Features
* **Automated Model Deployment:** The API automatically pulls the latest "Production" model from MLflow upon startup.
* **Performance Monitoring:** Custom Prometheus gauges track reconstruction error (MSE) per model version.
* **Persistent Analytics:** Named Docker volumes ensure that historical metrics and Grafana dashboards survive container restarts.
* **Scalable Inference:** Model weights are converted to ONNX format to ensure high throughput and low latency.

## 🛠️ Tech Stack
* **Frameworks:** FastAPI, PyTorch
* **MLOps:** MLflow
* **Observability:** Prometheus, Grafana
* **Inference:** ONNX Runtime
* **Infrastructure:** Docker, Docker Compose

## 🚦 Getting Started

### Prerequisites
* Docker & Docker Compose
* Python 3.10+ (for local development)

### Installation & Deployment
1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/vision-anomaly-detection.git
    cd vision-anomaly-detection
    ```
2.  **Launch the ecosystem:**
    ```bash
    docker-compose up -d --build
    ```
3.  **Access the services:**
    * **Inference UI:** `http://localhost:8081/docs`
    * **MLflow Registry:** `http://localhost:5000`
    * **Grafana Dashboard:** `http://localhost:3000` (Admin/Admin)
    * **Prometheus Metrics:** `http://localhost:9090`

## 📊 Monitoring in Action
The system exports custom metrics that allow for **Model Drift Detection**. By monitoring the `model_reconstruction_error` gauge in Grafana, engineers can identify when the model's accuracy begins to degrade due to changes in environmental lighting or camera calibration.

## 📈 Future Roadmap
- [ ] Implement A/B testing for model versions using a Load Balancer.
- [ ] Integrate Slack/Email alerts for anomaly spikes via Grafana Alertmanager.
- [ ] Add support for multi-class defect classification.
