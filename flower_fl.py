"""Flower demo: 1 server and 3 hospital clients. Run: python flower_fl.py"""
import re
import time
from datetime import datetime
from multiprocessing import Process

import flwr as fl
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROUNDS, ADDRESS, TARGET = 8, "127.0.0.1:8080", "class of diagnosis"


def load():
    frames = [pd.read_excel(f"hospital{i}_data.xlsx").assign(hospital=i) for i in (1, 2, 3)]
    df = pd.concat(frames, ignore_index=True).drop(columns=["diagnosis method", "patient_id", "patient_name", "phone", "weight_kg"], errors="ignore")
    owner = df.pop("hospital")
    X, y = df.drop(columns=TARGET), (df[TARGET] == 2).astype(int)
    Xtr, Xte, ytr, yte, own, _ = train_test_split(X, y, owner, test_size=0.25, stratify=y, random_state=1)
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte), ytr.values, yte.values, own.values


def make_model(params):
    model = LogisticRegression(warm_start=True, max_iter=3)
    model.classes_ = np.array([0, 1])
    model.coef_, model.intercept_ = params[0].copy(), params[1].copy()
    return model


class Hospital(fl.client.NumPyClient):
    def __init__(self, number):
        X, _, y, _, own = load()
        self.name, self.X, self.y = f"hospital{number}", X[own == number], y[own == number]

    def fit(self, parameters, config):
        model = make_model(parameters).fit(self.X, self.y)
        print(f"{self.name}: trained on {len(self.y)} patients", flush=True)
        return [model.coef_, model.intercept_], len(self.y), {}


def client(number):
    time.sleep(8)
    fl.client.start_client(server_address=ADDRESS, client=Hospital(number).to_client())


if __name__ == "__main__":
    raw = input("MONGO_URI paste kara (nako asel tar Enter): ").strip()
    found = re.search(r"mongodb(\+srv)?://[^\s\"']+", raw)
    uri = found.group(0) if found else ""
    if raw and not uri:
        print("Link 'mongodb+srv://' ne suru honari pahije. MongoDB madhe save honar nahi, training chalu rahil.")
    elif uri:
        print("Link olakhli:", uri.split("@")[-1])
    _, X_test, _, y_test, _ = load()
    results = []

    def evaluate(round_no, parameters, config):
        pred = make_model(parameters).predict(X_test)
        acc, rec = float(accuracy_score(y_test, pred)), float(recall_score(y_test, pred))
        if round_no:
            results.append({"round": round_no, "accuracy": acc, "recall": rec})
            print(f"Round {round_no}: accuracy {acc:.3f}, recall {rec:.3f}", flush=True)
        return 1 - acc, {"accuracy": acc}

    start = fl.common.ndarrays_to_parameters([np.zeros((1, X_test.shape[1])), np.zeros(1)])
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=3, min_available_clients=3,
        initial_parameters=start, evaluate_fn=evaluate)

    clients = [Process(target=client, args=(i,)) for i in (1, 2, 3)]
    for p in clients:
        p.start()
    fl.server.start_server(server_address=ADDRESS, config=fl.server.ServerConfig(num_rounds=ROUNDS),
                           strategy=strategy)
    for p in clients:
        p.join()

    if uri and results:
        from pymongo import MongoClient
        run = datetime.now().isoformat(timespec="seconds")
        MongoClient(uri)["fl_health"]["flower_runs"].insert_one({"run": run, "rounds": results})
        print("MongoDB madhe 'flower_runs' collection madhe save zale.")
    print("Flower training complete.")
