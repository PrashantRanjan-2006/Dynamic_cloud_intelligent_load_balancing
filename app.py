from __future__ import annotations
from pathlib import Path
from threading import Lock
from datetime import datetime
import os
import random
import tempfile
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from scheduler import choose_ml_server, choose_round_robin

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
TMP_DIR = Path(tempfile.gettempdir()) / "dynamic_cloud_lb"
MODEL_PATH = ROOT / "ml_model" / "workload_model.joblib"
TMP_MODEL_PATH = TMP_DIR / "workload_model.joblib"
DATA_PATH = ROOT / "dataset" / "server_workload.csv"
TMP_DATA_PATH = TMP_DIR / "server_workload.csv"
DELETED_MARKER = TMP_DIR / ".dataset_deleted"
lock = Lock()

FEATURES = ["cpu", "memory", "active_requests", "response_time", "previous_load"]

def build_synthetic_dataframe(rows=6000, seed=42):
    rng = np.random.default_rng(seed)
    cpu = rng.uniform(1, 99, rows)
    memory = rng.uniform(5, 99, rows)
    active_requests = rng.integers(0, 500, rows)
    response_time = rng.uniform(25, 550, rows)
    previous_load = rng.uniform(0, 100, rows)

    request_pressure = active_requests / 5.0
    response_pressure = response_time / 5.5
    noise = rng.normal(0, 4.0, rows)
    future_load = np.clip(
        0.38 * cpu
        + 0.27 * memory
        + 0.16 * request_pressure
        + 0.09 * response_pressure
        + 0.10 * previous_load
        + noise,
        0,
        100,
    )
    return pd.DataFrame({
        "cpu": cpu,
        "memory": memory,
        "active_requests": active_requests,
        "response_time": response_time,
        "previous_load": previous_load,
        "future_load": future_load,
    })

def get_active_data_path() -> Path | None:
    if DELETED_MARKER.exists():
        return None
    if TMP_DATA_PATH.exists():
        return TMP_DATA_PATH
    if DATA_PATH.exists():
        return DATA_PATH
    return None

def save_dataframe(df: pd.DataFrame) -> Path:
    if DELETED_MARKER.exists():
        DELETED_MARKER.unlink()
    for target in (DATA_PATH, TMP_DATA_PATH):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target, index=False)
            return target
        except OSError:
            continue
    raise RuntimeError("Unable to write dataset file.")

def load_model_bundle():
    for candidate in (MODEL_PATH, TMP_MODEL_PATH):
        if candidate.exists():
            return joblib.load(candidate)

    data_file = get_active_data_path()
    if data_file is not None:
        data = pd.read_csv(data_file)
    else:
        data = build_synthetic_dataframe()
        save_dataframe(data)

    X = data[FEATURES]
    y = data["future_load"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    bundle = {
        "model": model,
        "features": FEATURES,
        "metrics": {
            "mae": float(mean_absolute_error(y_test, predicted)),
            "rmse": float(mean_squared_error(y_test, predicted) ** 0.5),
            "r2": float(r2_score(y_test, predicted)),
        },
    }
    for target in (MODEL_PATH, TMP_MODEL_PATH):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, target)
            break
        except OSError:
            continue
    return bundle

MODEL_BUNDLE = load_model_bundle()

def make_pool(prefix):
    return [{
        "id": f"{prefix}-{i}",
        "name": f"Server {i}",
        "cpu": round(random.uniform(18, 48), 1),
        "memory": round(random.uniform(25, 55), 1),
        "active_requests": random.randint(8, 35),
        "response_time": round(random.uniform(65, 130), 1),
        "previous_load": round(random.uniform(20, 50), 1),
        "predicted_load": 0.0,
        "requests": 0,
        "status": "Online",
    } for i in range(1, 4)]

def new_state():
    return {
        "ml_servers": make_pool("ML"),
        "rr_servers": make_pool("RR"),
        "rr_cursor": 0,
        "total_requests": 0,
        "ml_response_sum": 0.0,
        "rr_response_sum": 0.0,
        "ml_samples": 0,
        "rr_samples": 0,
        "history": [],
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "tick": 0,
    }

state = new_state()

def server_response(server):
    # Transparent demonstration formula, not a measured production latency.
    return round(35 + server["cpu"] * 1.55 + server["memory"] * 0.28, 1)

def handle_request(pool, server, algorithm):
    if server is None:
        return 0.0
    cpu_bump = random.uniform(1.2, 3.8)
    mem_bump = random.uniform(0.2, 1.0)
    server["cpu"] = min(99.0, server["cpu"] + cpu_bump)
    server["memory"] = min(99.0, server["memory"] + mem_bump)
    server["active_requests"] += 1
    server["requests"] += 1
    server["response_time"] = server_response(server)
    server["previous_load"] = round(
        0.55 * server["previous_load"] + 0.45 * (0.55 * server["cpu"] + 0.45 * server["memory"]), 1
    )
    return server["response_time"]

def cool_down(pool):
    for server in pool:
        server["cpu"] = max(5.0, server["cpu"] - random.uniform(0.5, 1.8))
        server["memory"] = max(10.0, server["memory"] - random.uniform(0.05, 0.35))
        server["active_requests"] = max(0, server["active_requests"] - random.randint(0, 2))
        server["response_time"] = server_response(server)

def summarize(pool):
    for s in pool:
        s["cpu"] = round(s["cpu"], 1)
        s["memory"] = round(s["memory"], 1)
        s["response_time"] = round(s["response_time"], 1)
        s["predicted_load"] = round(s["predicted_load"], 1)
    return pool

def snapshot():
    ml_avg = state["ml_response_sum"] / state["ml_samples"] if state["ml_samples"] else 0
    rr_avg = state["rr_response_sum"] / state["rr_samples"] if state["rr_samples"] else 0
    ml_cpu = float(np.mean([s["cpu"] for s in state["ml_servers"]]))
    rr_cpu = float(np.mean([s["cpu"] for s in state["rr_servers"]]))
    return {
        "ml_servers": summarize(state["ml_servers"]),
        "rr_servers": summarize(state["rr_servers"]),
        "total_requests": state["total_requests"],
        "ml_avg_response": round(ml_avg, 1),
        "rr_avg_response": round(rr_avg, 1),
        "ml_avg_cpu": round(ml_cpu, 1),
        "rr_avg_cpu": round(rr_cpu, 1),
        "history": state["history"][-30:],
        "tick": state["tick"],
        "model_metrics": MODEL_BUNDLE.get("metrics", {}),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }

DIST_DIR = ROOT / "dist"

@app.get("/")
def index():
    for candidate in (
        DIST_DIR / "index.html",
        ROOT / "templates" / "index.html",
        ROOT / "index.html",
    ):
        if candidate.exists():
            return candidate.read_text(encoding="utf-8")
    return render_template("index.html")

@app.get("/assets/<path:filename>")
def serve_assets(filename):
    for base in (DIST_DIR / "assets", ROOT / "assets", ROOT):
        if (base / filename).exists():
            return send_from_directory(base, filename)
    return jsonify({"error": "Asset not found"}), 404

@app.get("/api/state")
def api_state():
    with lock:
        return jsonify(snapshot())

@app.post("/api/step")
def api_step():
    with lock:
        # Both algorithms receive the same number of simulated requests.
        requests_this_tick = random.randint(8, 14)
        ml_sum = rr_sum = 0.0
        for _ in range(requests_this_tick):
            ml_server = choose_ml_server(state["ml_servers"], MODEL_BUNDLE)
            rr_server, state["rr_cursor"] = choose_round_robin(
                state["rr_servers"], state["rr_cursor"]
            )
            ml_sum += handle_request(state["ml_servers"], ml_server, "ML")
            rr_sum += handle_request(state["rr_servers"], rr_server, "RR")
            state["total_requests"] += 1
            state["ml_samples"] += 1
            state["rr_samples"] += 1

        state["ml_response_sum"] += ml_sum
        state["rr_response_sum"] += rr_sum
        cool_down(state["ml_servers"])
        cool_down(state["rr_servers"])
        state["tick"] += 1
        ml_avg = state["ml_response_sum"] / state["ml_samples"]
        rr_avg = state["rr_response_sum"] / state["rr_samples"]
        state["history"].append({
            "tick": state["tick"],
            "ml_response": round(ml_avg, 1),
            "rr_response": round(rr_avg, 1),
            "ml_cpu": round(float(np.mean([s["cpu"] for s in state["ml_servers"]])), 1),
            "rr_cpu": round(float(np.mean([s["cpu"] for s in state["rr_servers"]])), 1),
        })
        return jsonify(snapshot())

@app.post("/api/reset")
def api_reset():
    global state
    with lock:
        state = new_state()
        return jsonify(snapshot())

@app.get("/api/dataset")
def api_dataset():
    active_path = get_active_data_path()
    if active_path is None:
        return jsonify({"error": "Dataset not found. Generate or upload a CSV dataset."}), 404

    offset = max(0, request.args.get("offset", default=0, type=int))
    limit = min(200, max(1, request.args.get("limit", default=25, type=int)))

    df = pd.read_csv(active_path)
    total_rows = len(df)
    offset = min(offset, max(0, total_rows - 1)) if total_rows else 0
    slice_df = df.iloc[offset : offset + limit].copy()
    for col in slice_df.select_dtypes(include="float").columns:
        slice_df[col] = slice_df[col].round(2)

    summary = {
        col: {
            "min": round(float(df[col].min()), 2),
            "mean": round(float(df[col].mean()), 2),
            "max": round(float(df[col].max()), 2),
        }
        for col in df.columns
    }

    display_file = (
        str(active_path.relative_to(ROOT)).replace("\\", "/")
        if active_path.is_relative_to(ROOT)
        else f"dataset/{active_path.name}"
    )

    return jsonify({
        "file": display_file,
        "total_rows": total_rows,
        "columns": list(df.columns),
        "offset": offset,
        "limit": limit,
        "rows": slice_df.to_dict(orient="records"),
        "summary": summary,
    })

@app.get("/api/dataset/download")
def api_dataset_download():
    active_path = get_active_data_path()
    if active_path is None:
        return jsonify({"error": "Dataset not found. Generate or upload a CSV dataset."}), 404
    return send_file(active_path, as_attachment=True, download_name="server_workload.csv")

REQUIRED_DATASET_COLUMNS = [
    "cpu",
    "memory",
    "active_requests",
    "response_time",
    "previous_load",
    "future_load",
]

@app.post("/api/dataset/upload")
def api_dataset_upload():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "No CSV file provided."}), 400
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        return jsonify({"error": f"Invalid CSV file: {exc}"}), 400

    missing = [c for c in REQUIRED_DATASET_COLUMNS if c not in df.columns]
    if missing:
        return jsonify({
            "error": f"Missing required columns: {', '.join(missing)}"
        }), 400
    if df.empty:
        return jsonify({"error": "Uploaded CSV has no rows."}), 400

    save_dataframe(df)
    return jsonify({
        "message": f"Uploaded {uploaded.filename} ({len(df):,} rows).",
        "total_rows": len(df),
    })

@app.post("/api/dataset/generate")
def api_dataset_generate():
    df = build_synthetic_dataframe()
    save_dataframe(df)
    return jsonify({
        "message": f"Generated synthetic dataset ({len(df):,} rows).",
        "total_rows": len(df),
    })

@app.delete("/api/dataset")
def api_dataset_delete():
    active_path = get_active_data_path()
    if active_path is None:
        return jsonify({"error": "Dataset already removed."}), 404

    for target in (TMP_DATA_PATH, DATA_PATH):
        if target.exists():
            try:
                target.unlink()
            except OSError:
                pass
    DELETED_MARKER.parent.mkdir(parents=True, exist_ok=True)
    DELETED_MARKER.write_text("deleted", encoding="utf-8")
    return jsonify({"message": "Dataset removed."})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
