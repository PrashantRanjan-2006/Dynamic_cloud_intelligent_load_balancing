"""Generate reproducible synthetic training data for the workload predictor."""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
ROWS = 6000
OUT = Path("dataset/server_workload.csv")

def main():
    rng = np.random.default_rng(SEED)
    cpu = rng.uniform(1, 99, ROWS)
    memory = rng.uniform(5, 99, ROWS)
    active_requests = rng.integers(0, 500, ROWS)
    response_time = rng.uniform(25, 550, ROWS)
    previous_load = rng.uniform(0, 100, ROWS)

    # Synthetic target: a labelled estimate of near-future load.
    request_pressure = active_requests / 5.0
    response_pressure = response_time / 5.5
    noise = rng.normal(0, 4.0, ROWS)
    future_load = (
        0.38 * cpu
        + 0.27 * memory
        + 0.16 * request_pressure
        + 0.09 * response_pressure
        + 0.10 * previous_load
        + noise
    )
    future_load = np.clip(future_load, 0, 100)

    df = pd.DataFrame({
        "cpu": cpu,
        "memory": memory,
        "active_requests": active_requests,
        "response_time": response_time,
        "previous_load": previous_load,
        "future_load": future_load,
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Created {OUT} with {len(df):,} synthetic rows.")

if __name__ == "__main__":
    main()
