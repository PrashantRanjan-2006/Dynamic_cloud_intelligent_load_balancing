"""Train and save the Random Forest workload regression model."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA = Path("dataset/server_workload.csv")
MODEL_DIR = Path("ml_model")
MODEL_PATH = MODEL_DIR / "workload_model.joblib"

FEATURES = ["cpu", "memory", "active_requests", "response_time", "previous_load"]
TARGET = "future_load"

def main():
    if not DATA.exists():
        raise FileNotFoundError("Dataset not found. Run: python generate_data.py")

    data = pd.read_csv(DATA)
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=140,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predicted)),
        "rmse": float(mean_squared_error(y_test, predicted) ** 0.5),
        "r2": float(r2_score(y_test, predicted)),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "metrics": metrics}, MODEL_PATH)
    print("Model saved:", MODEL_PATH)
    print(f"MAE: {metrics['mae']:.2f} | RMSE: {metrics['rmse']:.2f} | R²: {metrics['r2']:.3f}")

if __name__ == "__main__":
    main()
