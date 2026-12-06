# Dynamic Cloud Intelligent Load Balancing

A web-based, educational simulator that compares a machine-learning workload scheduler with a Round Robin baseline. A Random Forest regressor estimates each server's near-future load, and the dashboard visualizes the two scheduling strategies across separate simulated server pools.

> **Live demo:** [Open the Dynamic Cloud Load Balancing dashboard](https://dynamic-cloud-intelligent-load-bala.vercel.app)
>
> The demo link is the repository's configured deployment homepage. For a self-contained experience, run the application locally using the instructions below.

## What it does

- Simulates two pools of three servers: one managed by the ML scheduler and one by Round Robin.
- Sends both strategies the same number of simulated requests in each simulation step.
- Uses a Random Forest regression model to predict server load from CPU, memory, active requests, response time, and previous load.
- Routes each simulated request to the online server with the lowest predicted load; Round Robin cycles through its online servers.
- Displays server metrics, model evaluation metrics, and rolling charts for average response time and CPU utilization.
- Provides controls to run, pause, step through, reset, and change the speed of the simulation.
- Includes a dataset explorer to view, download, generate, upload, or remove the CSV dataset.

## How it works

The backend creates independent simulated server pools and updates their synthetic CPU, memory, active-request, and response-time values as requests are routed. At each step, both schedulers receive an equal number of requests. The ML scheduler predicts load for each online server and chooses the lowest prediction; the baseline chooses servers in cyclic order.

The workload model is a `RandomForestRegressor` trained to estimate `future_load` from five input features. The included data generator creates 6,000 reproducible synthetic records. The dashboard reports model MAE, RMSE, and R² alongside the simulation metrics.

```text
React dashboard (Vite development server or Flask-served build)
                    │ /api/*
                    ▼
             Flask application
              ├── ML scheduler ── Random Forest model
              └── Round Robin scheduler
                    │
                    ▼
           Synthetic server pools and dataset
```

## Technology

- **Frontend:** React, Vite, Chart.js, and Lucide icons
- **Backend:** Python, Flask, NumPy, and pandas
- **Machine learning:** scikit-learn Random Forest regression; joblib model persistence

## Requirements

- Python 3.10 or newer
- Node.js and npm only if you want to run the frontend in Vite development mode or rebuild its assets
- Internet access for Google Fonts; the application and Chart.js assets are served locally

## Run locally

### Linux or macOS

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

### Windows PowerShell

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

The Flask application loads a saved model if available. If no model is present, it builds the default synthetic dataset and trains a model when the application starts. The app binds to `127.0.0.1:5000` and runs with Flask debug mode enabled for local development.

### Optional: generate data and train the model explicitly

To create the reproducible 6,000-row dataset and train the standalone model before starting the app:

```bash
python generate_data.py
python train_model.py
python app.py
```

The generated CSV is written to `dataset/server_workload.csv`, and the trained model bundle is written to `ml_model/workload_model.joblib`. The app can also start without these files and will initialize its own synthetic data and model.

### Optional: run the frontend in Vite development mode

The repository includes a prebuilt frontend served by Flask. To work on the React source with Vite hot reload, run the backend and frontend in separate terminals.

Terminal 1, from the repository root:

```bash
python app.py
```

Terminal 2:

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite (normally [http://localhost:5173](http://localhost:5173)). Vite proxies `/api` requests to the Flask server at `http://127.0.0.1:5000`.

To rebuild the frontend bundle for Flask to serve:

```bash
cd frontend
npm install
npm run build
```

The build is written to the repository's `dist/` directory.

## Using the dashboard

1. Select **Run** to start the simulation. Use **Pause** to stop it, **Step** to advance once, or **Reset** to start with fresh simulated server pools.
2. Select **Fast**, **Normal**, or **Slow** to change the automatic simulation interval.
3. Compare the ML and Round Robin response-time and CPU charts, average metrics, and per-server status, load, and request counts.
4. Open **Dataset** to inspect summary statistics and rows, download the active CSV, generate synthetic data, upload a CSV, or remove the active dataset.

The charts display the most recent 30 simulation ticks. The displayed average response-time values and server telemetry are generated by the simulator; they are not measurements from real cloud services.

## Dataset format

The training dataset must be a CSV containing these columns:

| Column | Meaning |
| --- | --- |
| `cpu` | Simulated server CPU utilization |
| `memory` | Simulated server memory utilization |
| `active_requests` | Number of active requests on the server |
| `response_time` | Simulated response time |
| `previous_load` | Previous server load estimate |
| `future_load` | Target value used to train the workload regressor |

`generate_data.py` creates the dataset with a fixed random seed for repeatability. The dashboard's dataset upload and generate actions update the active CSV used by the dataset explorer; they do **not** retrain the already-loaded model. To train using a replacement dataset, place it at `dataset/server_workload.csv`, run `python train_model.py`, and restart the Flask application.

## HTTP API

The Flask backend exposes the following endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/state` | Get current server, simulation, history, and model metrics |
| `POST` | `/api/step` | Advance the simulation by one tick |
| `POST` | `/api/reset` | Reset simulation state and server pools |
| `GET` | `/api/dataset` | Get dataset metadata, summary statistics, and a page of rows; accepts `offset` and `limit` query parameters |
| `GET` | `/api/dataset/download` | Download the active dataset as `server_workload.csv` |
| `POST` | `/api/dataset/upload` | Upload and replace the active dataset using multipart form field `file` |
| `POST` | `/api/dataset/generate` | Generate a new synthetic dataset |
| `DELETE` | `/api/dataset` | Remove the active dataset |

Dataset requests are paginated; the API caps `limit` at 200 rows per request.

## Repository layout

```text
.
├── app.py                 # Flask routes, simulation state, model initialization
├── scheduler.py           # ML and Round Robin server selection
├── generate_data.py       # Reproducible synthetic training data generator
├── train_model.py         # Train and save the Random Forest model
├── requirements.txt       # Python dependencies
├── index.html             # Prebuilt frontend entry point served by Flask
├── index-*.js / *.css     # Prebuilt frontend assets
└── frontend/
    ├── src/               # React dashboard and styles
    ├── index.html
    ├── package.json
    └── vite.config.js     # Frontend build settings and API development proxy
```

Generated training data and model files are created under `dataset/` and `ml_model/` when the explicit generation and training scripts are used.

## Limitations

- The dataset, server health, request traffic, and response-time values are synthetic.
- Response time is a demonstration formula based on simulated CPU and memory values, not real network latency.
- The two schedulers use independent simulated pools. Equal request counts make the simulation comparable, but do not constitute a controlled cloud performance benchmark.
- This project does not provision or connect to AWS, Azure, Google Cloud, or real application servers.
- Uploading a dataset only replaces the CSV available in the explorer; model retraining is a separate step.

Use real telemetry, production-grade request dispatch, health checks, security controls, and load testing before adapting this educational simulator for a real deployment.
