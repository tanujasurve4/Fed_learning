import os
import re

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from pymongo import MongoClient
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "class of diagnosis"
app = Flask(__name__)
client = None


def connect(text):
    global client
    found = re.search(r"mongodb(\+srv)?://[^\s\"']+", text)
    if not found:
        raise SystemExit("Link 'mongodb+srv://' ne suru vhayla pahije.")
    client = MongoClient(found.group(0), serverSelectionTimeoutMS=8000)


if os.environ.get("MONGO_URI"):
    connect(os.environ["MONGO_URI"])


def load():
    """Global model from MongoDB, with the same scaling as the Streamlit app."""
    model = client["fl_health"]["model"].find_one({"_id": "latest"})
    if not model:
        return None
    names = sorted(u["_id"] for u in client["fl_health"]["users"].find({"role": "Hospital", "status": "approved"}))
    rows = [r for h in names
            for r in client["fl_" + "".join(c if c.isalnum() else "_" for c in h)[:30]]["patients"].find({}, {"_id": 0})]
    X = pd.DataFrame(rows).drop(columns=["hospital", "patient_id"])
    y = (X.pop(TARGET) == 2).astype(int)
    X_train = train_test_split(X, y, test_size=0.25, stratify=y, random_state=1)[0]
    return model, StandardScaler().fit(X_train), list(X.columns)


@app.get("/")
def home():
    return jsonify(service="Federated model API", endpoints=["GET /metrics", "POST /predict"])


@app.get("/metrics")
def metrics():
    loaded = load()
    if not loaded:
        return jsonify(error="No trained model yet"), 404
    model = loaded[0]
    return jsonify(trained_at=model["time"], **model["history"][-1])


@app.post("/predict")
def predict():
    loaded = load()
    if not loaded:
        return jsonify(error="No trained model yet"), 404
    model, scaler, columns = loaded
    data = request.get_json(silent=True) or {}
    missing = [c for c in columns if c not in data]
    if missing:
        return jsonify(error="Missing values", missing=missing), 400
    try:
        row = pd.DataFrame([[float(data[c]) for c in columns]], columns=columns)
    except (TypeError, ValueError):
        return jsonify(error="All values must be numbers"), 400
    w = np.array(model["w"])
    p = float(1 / (1 + np.exp(-(scaler.transform(row)[0] @ w[:-1] + w[-1]))))
    return jsonify(prediction="Mesothelioma" if p >= 0.5 else "Healthy", probability=round(p, 3),
                   note="Synthetic data, not medical evidence")


if __name__ == "__main__":
    if client is None:
        connect(input("MONGO_URI paste kara: "))
    app.run(port=5000)
