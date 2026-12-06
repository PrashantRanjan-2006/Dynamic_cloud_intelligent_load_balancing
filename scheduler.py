"""Scheduling strategies used by the Dynamic Cloud demonstration."""
from __future__ import annotations
import numpy as np

FEATURES = ["cpu", "memory", "active_requests", "response_time", "previous_load"]

def predict_load(model_bundle, server):
    model = model_bundle["model"]
    row = np.array([[
        server["cpu"],
        server["memory"],
        server["active_requests"],
        server["response_time"],
        server["previous_load"],
    ]], dtype=float)
    return float(np.clip(model.predict(row)[0], 0, 100))

def choose_ml_server(servers, model_bundle):
    """Choose the online server with the lowest predicted near-future load."""
    candidates = [s for s in servers if s["status"] == "Online"]
    if not candidates:
        return None
    for server in candidates:
        server["predicted_load"] = round(predict_load(model_bundle, server), 1)
    return min(candidates, key=lambda s: (s["predicted_load"], s["cpu"]))

def choose_round_robin(servers, cursor):
    candidates = [s for s in servers if s["status"] == "Online"]
    if not candidates:
        return None, cursor
    selected = candidates[cursor % len(candidates)]
    return selected, cursor + 1
