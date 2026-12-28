import hashlib
import json
import threading
import time
import warnings
from datetime import datetime, timedelta, timezone

import bcrypt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from web3 import Web3

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Secure Federated Learning", layout="wide")

HOSPITALS = []  # filled from the uploaded data
TARGET = "class of diagnosis"
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
PRIVATE = ["patient_id", "patient_name", "phone", "weight_kg"]
PAGES = {"Hospital": ["Upload data", "My training", "Dashboard"],
         "Admin": ["Dashboard", "Approvals", "Training", "Flower results", "Ledger", "Event log"],
         "Doctor": ["Dashboard", "Prediction"],
         "Regulator": ["Dashboard", "Flower results", "Ledger", "Compliance", "Event log"]}


@st.cache_resource
def store():
    return {"out": None, "events": [], "predictions": []}


def log(action):
    database()["events"].insert_one({"Time": stamp(), "User": st.session_state.get("user", "-"),
                                     "Role": st.session_state.get("role", "-"), "Action": action})


@st.cache_data(ttl=60)
def load_data():
    df = pd.DataFrame([row for h in hospital_names() for row in patients(h).find({}, {"_id": 0})])
    if df.empty or "patient_id" not in df.columns or df["hospital"].nunique() < 2:
        return None
    owner, ids = df.pop("hospital"), df.pop("patient_id")
    X, y = df.drop(columns=TARGET), (df[TARGET] == 2).astype(int)
    X_train, X_test, y_train, y_test, own_train, own_test, _, id_test = train_test_split(
        X, y, owner, ids, test_size=0.25, stratify=y, random_state=1)
    scaler = StandardScaler().fit(X_train)
    return (scaler.transform(X_train), scaler.transform(X_test), y_train.values, y_test.values,
            X_test.reset_index(drop=True), scaler, X_train.median(), own_train.values,
            own_test.values, id_test.values)


def train_local(global_w, X, y):
    model = LogisticRegression(warm_start=True, max_iter=3)
    model.fit(X, y)
    model.coef_ = global_w[:-1].reshape(1, -1)
    model.intercept_ = global_w[-1:]
    model.fit(X, y)
    return np.append(model.coef_[0], model.intercept_[0])


def to_hash(weights, previous):
    return hashlib.sha256((previous + str(np.round(np.asarray(weights, dtype=np.float64), 6).tolist())).encode()).hexdigest()


def fedavg(updates):
    total = sum(n for _, n in updates)
    return sum(w * n / total for w, n in updates)


def predict_proba(w, X):
    return 1 / (1 + np.exp(-(X @ w[:-1] + w[-1])))


def scores(w, X, y):
    p = predict_proba(w, X)
    pred = (p >= 0.5).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, p), "Log loss": log_loss(y, p)}


def fit_weights(X, y, iterations):
    model = LogisticRegression(max_iter=iterations).fit(X, y)
    return np.append(model.coef_[0], model.intercept_[0])


def chain_intact(ledger):
    links = [("GENESIS", *ledger["Previous"].iloc[:1])] + list(zip(ledger["Hash"].iloc[:-1], ledger["Previous"].iloc[1:]))
    return all(a == b for a, b in links)


def need_model():
    if store()["out"] is None:
        store()["out"] = load_model()
    if store()["out"] is None:
        st.info("No model trained yet. The admin starts training from the Training page.")
        return None
    return store()["out"]


@st.cache_resource
def database():
    return MongoClient(st.secrets["MONGO_URI"], serverSelectionTimeoutMS=8000)["fl_health"]


def users():
    return database()["users"]


def hospital_db(h):
    return database().client["fl_" + "".join(c if c.isalnum() else "_" for c in h)[:30]]


def patients(h):
    return hospital_db(h)["patients"]


def private(h):
    return hospital_db(h)["private"]


def hospital_names():
    return sorted(u["_id"] for u in users().find({"role": "Hospital", "status": "approved"}))


def stamp():
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d-%m-%Y %H:%M:%S")


def save_model(out):
    doc = {**out, "w": out["w"].tolist(), "history": out["history"].to_dict("records"),
           "ledger": out["ledger"].to_dict("records")}
    doc = json.loads(json.dumps(doc, default=lambda v: v.item()))
    database()["model"].replace_one({"_id": "latest"}, doc, upsert=True)


def load_model():
    doc = database()["model"].find_one({"_id": "latest"})
    if doc:
        doc.pop("_id")
        doc.update(w=np.array(doc["w"]), history=pd.DataFrame(doc["history"]), ledger=pd.DataFrame(doc["ledger"]))
    return doc


def flash(message):
    st.session_state["flash"] = message


def show_flash():
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))


def fl_state():
    return database()["fl_state"].find_one({"_id": "current"})


ABI = [{"type": "function", "name": "saveHash", "stateMutability": "nonpayable", "outputs": [],
        "inputs": [{"name": "run", "type": "uint256"}, {"name": "round", "type": "uint256"},
                   {"name": "hospital", "type": "string"}, {"name": "hash", "type": "string"}]},
       {"type": "function", "name": "getHash", "stateMutability": "view", "outputs": [{"name": "", "type": "string"}],
        "inputs": [{"name": "run", "type": "uint256"}, {"name": "round", "type": "uint256"},
                   {"name": "hospital", "type": "string"}]}]


@st.cache_resource
def chain():
    if not all(k in st.secrets for k in ("RPC_URL", "CONTRACT_ADDRESS", "PRIVATE_KEY")):
        return None
    w3 = Web3(Web3.HTTPProvider(st.secrets["RPC_URL"], request_kwargs={"timeout": 30}))
    contract = w3.eth.contract(address=Web3.to_checksum_address(st.secrets["CONTRACT_ADDRESS"]), abi=ABI)
    return w3, contract, w3.eth.account.from_key(st.secrets["PRIVATE_KEY"])


@st.cache_resource
def training_lock():
    return threading.Lock()


def chain_get(run, r, name):
    return chain()[1].functions.getHash(run, r, name).call()


def chain_save(run, r, name, value):
    w3, contract, account = chain()
    if chain_get(run, r, name) == value:
        return ""
    tx = contract.functions.saveHash(run, r, name, value).build_transaction(
        {"from": account.address, "nonce": w3.eth.get_transaction_count(account.address, "pending")})
    sent = w3.eth.send_raw_transaction(account.sign_transaction(tx).raw_transaction)
    if w3.eth.wait_for_transaction_receipt(sent, timeout=180)["status"] != 1:
        raise RuntimeError("Transaction failed on the blockchain")
    return "https://sepolia.etherscan.io/tx/0x" + bytes(sent).hex()


def start_training(rounds, verify, by):
    database()["model"].delete_many({})
    database()["updates"].delete_many({})
    database()["fl_state"].replace_one({"_id": "current"}, {
        "round": 1, "total": rounds, "verify": verify, "status": "waiting", "by": by, "started": stamp(),
        "run_id": time.time_ns() if chain() else None,
        "w": [0.0] * (X_train.shape[1] + 1), "last_hash": "GENESIS"}, upsert=True)
    store()["out"] = None


def submit_update(me, tamper):
    stt = fl_state()
    mine = own_train == me
    run = stt.get("run_id")
    if run and stt["round"] > 1 and chain_get(run, stt["round"] - 1, "global") != to_hash(stt["w"], "global"):
        raise RuntimeError("The global model does not match the hash on the blockchain")
    update = train_local(np.array(stt["w"]), X_train[mine], y_train[mine])
    update = update.astype(np.float64)
    logged = to_hash(update, stt["last_hash"])
    sent = -3 * update if tamper else update
    tx = chain_save(run, stt["round"], me, logged) if run else ""
    database()["updates"].insert_one({"tx": tx, "round": stt["round"], "hospital": me, "n": int(mine.sum()), "w": sent.tolist(),
                                      "hash": logged, "previous": stt["last_hash"], "seq": time.time_ns()})
    database()["fl_state"].update_one({"_id": "current"}, {"$set": {"last_hash": logged}})
    database()["update_history"].insert_one({"run": stt["started"], "round": stt["round"], "hospital": me, "time": stamp(),
                                             "patients": int(mine.sum()), "global_w_received": stt["w"],
                                             "w_sent": sent.tolist(), "hash": logged})
    log(f"Sent update for round {stt['round']}")


def aggregate_round(by):
    stt = fl_state()
    r, total = stt["round"], stt["total"]
    ups = list(database()["updates"].find({"round": r}).sort("seq", 1))
    accepted, rows, check = [], [], 0.0
    for u in ups:
        sent = np.array(u["w"])
        start = time.perf_counter()
        expected = chain_get(stt["run_id"], r, u["hospital"]) if stt.get("run_id") else u["hash"]
        ok = to_hash(sent, u["previous"]) == expected
        check += time.perf_counter() - start
        if ok or not stt["verify"]:
            accepted.append((sent, u["n"]))
        rows.append({"Round": r, "Hospital": u["hospital"], "Samples": u["n"], "Previous": u["previous"], "Hash": u["hash"], "Tx": u.get("tx", ""),
                     "Status": "Verified" if ok else ("Rejected" if stt["verify"] else "Tampered, accepted")})
    w = fedavg(accepted) if accepted else np.array(stt["w"])
    if stt.get("run_id"):
        chain_save(stt["run_id"], r, "global", to_hash(w, "global"))
    prior = load_model()
    history = pd.DataFrame(prior["history"] if prior else [])
    history = pd.concat([history, pd.DataFrame([{"Round": r, "Updates used": len(accepted), **scores(w, X_test, y_test)}])],
                        ignore_index=True)
    ledger = pd.concat([prior["ledger"] if prior else pd.DataFrame(), pd.DataFrame(rows)], ignore_index=True)
    central = scores(fit_weights(X_train, y_train, 3 * total), X_test, y_test)
    alone = {f"{h} alone": scores(fit_weights(X_train[own_train == h], y_train[own_train == h], 3 * total),
                                  X_test, y_test)["Accuracy"] for h in HOSPITALS}
    bad = sorted(set(ledger.loc[ledger["Status"] != "Verified", "Hospital"]))
    missing = sorted({h for h in HOSPITALS for rr in range(1, r + 1) if not ((ledger["Round"] == rr) & (ledger["Hospital"] == h)).any()})
    prior_check = prior["check_ms"] * (r - 1) if prior else 0.0
    out = dict(w=w, history=history, ledger=ledger, central=central, alone=alone, check_ms=(prior_check + check * 1000) / r,
               settings={"Rounds": total, "Offline": ", ".join(missing) or "None", "Attacker": ", ".join(bad) or "None",
                         "Verification": stt["verify"]}, by=by, time=stamp())
    save_model(out)
    store()["out"] = out
    database()["ledger"].insert_many([{**row, "Run": stt["started"]} for row in rows])
    database()["fl_state"].update_one({"_id": "current"}, {"$set": {
        "w": w.tolist(), "round": r if r >= total else r + 1, "status": "finished" if r >= total else "waiting"}})
    for row in rows:
        if row["Status"] != "Verified":
            log(f"Round {r}: {row['Hospital']} update {row['Status'].lower()}")
    log(f"Aggregated round {r} of {total} with {len(accepted)} updates")


def upload():
    st.header("Upload patient data")
    me = st.session_state["user"]
    st.write(f"Records saved for **{me}**: {patients(me).count_documents({})}")
    st.caption("Names, phone and weight are saved in a private store of this hospital. Training never reads them.")
    file = st.file_uploader("Excel file (.xlsx)", type="xlsx")
    if file and st.button("Save to database", type="primary"):
        df = pd.read_excel(file).drop(columns="diagnosis method", errors="ignore").drop_duplicates().dropna()
        need = list(pd.read_excel("synthetic_mesothelioma.xlsx", sheet_name="Data", nrows=0)
                    .drop(columns="diagnosis method", errors="ignore").columns)
        clinical = [c for c in df.columns if c not in PRIVATE]
        if sorted(df.columns) != sorted(need + PRIVATE) or not all(pd.api.types.is_numeric_dtype(df[c]) for c in clinical):
            st.error("Wrong columns or non-numeric values. Use the hospital file format (patient_id, patient_name, phone, weight_kg + clinical columns).")
        elif df["patient_id"].duplicated().any():
            st.error("patient_id must be unique.")
        elif not set(df[TARGET]) == {1, 2} or df[TARGET].value_counts().min() < 5:
            st.error("The diagnosis column needs at least 5 rows each of 1 and 2.")
        else:
            patients(me).delete_many({})
            private(me).delete_many({})
            patients(me).insert_many(df[need + ["patient_id"]].assign(hospital=me).to_dict("records"))
            private(me).insert_many(df[PRIVATE].assign(hospital=me).to_dict("records"))
            load_data.clear()
            database()["model"].delete_many({})
            database()["fl_state"].delete_many({})
            database()["updates"].delete_many({})
            store()["out"] = None
            log(f"Uploaded {len(df)} records")
            st.success(f"Saved {len(df)} records. The admin must train the model again.")


def enter(user, role, hospital=None):
    st.session_state["user"], st.session_state["role"], st.session_state["hospital"] = user, role, hospital
    log("Logged in")
    st.rerun()


def login():
    about, box = st.columns([1.1, 1], gap="large")
    with about:
        ui.hero("Secure Federated Learning", "Hospitals train one model together. Patient rows are never sent in model updates.")
        ui.steps(["Each hospital trains on its own data", "Only weights are shared, with a hash on the blockchain",
                  "Verified updates form the global model", "Doctors predict with the global model"])
    with box:
        sign_in, register = st.tabs(["Login", "Register"])
        with sign_in, st.form("login"):
            user = st.text_input("Username").strip().lower()
            password = st.text_input("Password", type="password", max_chars=50)
            if st.form_submit_button("Log in", type="primary"):
                if user == "admin":
                    if password == st.secrets["ADMIN_PASSWORD"]:
                        enter("admin", "Admin")
                    st.error("Wrong username or password")
                else:
                    try:
                        u = users().find_one({"_id": user})
                    except PyMongoError:
                        st.error("Database connection failed. Check MONGO_URI in Secrets.")
                        return
                    if not u or not bcrypt.checkpw(password.encode()[:72], u["password"]):
                        st.error("Wrong username or password")
                    elif u["status"] != "approved":
                        st.warning("Waiting for admin approval")
                    else:
                        enter(user, u["role"], u.get("hospital"))
        with register, st.form("register"):
            name = st.text_input("New username").strip().lower()
            new = st.text_input("New password (at least 8 characters)", type="password", max_chars=50)
            role = st.selectbox("Role", ["Hospital", "Doctor", "Regulator"])
            try:
                approved = [u["_id"] for u in users().find({"role": "Hospital", "status": "approved"})]
            except PyMongoError:
                approved = []
            hospital = st.selectbox("Your hospital (only for Doctor)", ["-"] + approved)
            if st.form_submit_button("Register"):
                if not name or name == "admin" or len(new) < 8:
                    st.error("Choose another username, and a password of 8 or more characters")
                    return
                if role == "Doctor" and hospital == "-":
                    st.error("A doctor must choose a hospital")
                    return
                try:
                    users().insert_one({"_id": name, "role": role, "status": "pending",
                                        "password": bcrypt.hashpw(new.encode()[:72], bcrypt.gensalt()),
                                        **({"hospital": hospital} if role == "Doctor" else {})})
                    st.success("Registered. Wait for admin approval.")
                except DuplicateKeyError:
                    st.error("This username is already taken")
                except PyMongoError:
                    st.error("Database connection failed. Check MONGO_URI in Secrets.")
        with sign_in:
            ui.forgot_password(database(), stamp)


def approvals():
    st.header("Pending registrations")
    try:
        pending = list(users().find({"status": "pending"}))
        if not pending:
            st.info("No pending requests.")
        for u in pending:
            name, yes, no = st.columns([3, 1, 1])
            name.write(f"**{u['_id']}** ({u['role']}" + (f", {u['hospital']})" if u.get("hospital") else ")"))
            if yes.button("Approve", key=f"yes_{u['_id']}"):
                users().update_one({"_id": u["_id"]}, {"$set": {"status": "approved"}})
                log(f"Approved {u['_id']}")
                st.rerun()
            if no.button("Reject", key=f"no_{u['_id']}"):
                users().delete_one({"_id": u["_id"]})
                log(f"Rejected {u['_id']}")
                st.rerun()
    except PyMongoError:
        st.error("Database connection failed. Check MONGO_URI in Secrets.")


def dashboard():
    role = st.session_state["role"]
    ui.title("Dashboard", "Welcome back! Here is the status of your federated model.")
    ui.hero("Train together, keep data private ✦", "Hospitals share model weights, not patient rows.")
    action = {"Admin": ("➕ Start training", "Training"), "Hospital": ("➕ Upload data", "Upload data"),
              "Doctor": ("➕ New prediction", "Prediction"), "Regulator": ("🔎 Check ledger", "Ledger")}[role]
    st.button(action[0], type="primary", on_click=ui.go, args=(action[1],))
    names = hospital_names()
    latest = load_model()
    ui.stats([("🏥", "Hospitals", len(names), "Approved"),
              ("🧑‍⚕️", "Patient records", sum(patients(h).count_documents({}) for h in names), "Across hospitals"),
              ("🔁", "Rounds", len(latest["history"]) if latest else 0, "Last training"),
              ("✅", "Verified updates", int((latest["ledger"]["Status"] == "Verified").sum()) if latest else 0, "On the ledger")])
    out = need_model()
    if out is None:
        return
    final = out["history"].iloc[-1]
    ui.cards([(m, f"{final[m]:.1%}", f"{(final[m] - out['central'][m]) * 100:+.1f} points vs centralized") for m in METRICS])
    overview, charts, details = st.tabs(["Overview", "Charts", "All numbers"])

    with overview:
        gap = out["central"]["Accuracy"] - final["Accuracy"]
        if gap <= 0:
            st.success(f"Federated accuracy is {-gap:.1%} higher than the centralized model.")
        elif gap <= 0.05:
            st.success(f"Federated accuracy is within {gap:.1%} of the centralized model (target: 5%).")
        else:
            st.warning(f"Federated accuracy is {gap:.1%} below the centralized model (target: 5%).")
        ledger = out["ledger"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rounds", len(out["history"]))
        c2.metric("Verified updates", int((ledger["Status"] == "Verified").sum()))
        c3.metric("Tampered updates", int((ledger["Status"] != "Verified").sum()))
        c4.metric("Verification time per round", f"{out['check_ms']:.3f} ms")
        st.caption(f"Trained by {out['by']} at {out['time']}. " + ", ".join(f"{k}: {v}" for k, v in out["settings"].items()))
    with charts:
        left, right = st.columns(2)
        left.subheader("Metrics per round")
        left.line_chart(out["history"].set_index("Round")[["Accuracy", "F1", "ROC-AUC", "Log loss"]])
        right.subheader("Accuracy comparison")
        right.bar_chart(pd.Series({"Federated": final["Accuracy"], "Centralized": out["central"]["Accuracy"], **out["alone"]},
                                  name="Accuracy"))
    with details:
        table = pd.DataFrame({"Federated": final[METRICS + ["Log loss"]], "Centralized": pd.Series(out["central"])})
        st.dataframe(table.round(4), width="stretch")


def training():
    st.header("Training control")
    show_flash()
    st.subheader("Hospital nodes and their private data")
    for col, h in zip(st.columns(len(HOSPITALS)), HOSPITALS):
        y_h = y_train[own_train == h]
        col.metric(h, f"{len(y_h)} patients")
        col.write(f"Mesothelioma: {int(y_h.sum())}  |  Healthy: {int(len(y_h) - y_h.sum())}")
    st.info(f"Each hospital trains on its own data and sends only {X_train.shape[1] + 1} numbers (model weights). "
            "Patient rows, names, phone and weight stay inside the hospital.")
    stt = fl_state()
    if not stt or stt["status"] != "waiting":
        if stt:
            st.success(f"Last training finished after {stt['total']} rounds. Open the Dashboard.")
        left, right = st.columns(2)
        rounds = left.slider("Federated rounds", 1, 15, 8)
        verify = right.checkbox("Blockchain verification on", value=True)
        if st.button("Start new training", type="primary"):
            start_training(rounds, verify, st.session_state["user"])
            log(f"Started training: {rounds} rounds, verification {verify}")
            flash("Training started. Hospitals can now train locally and send their updates.")
            st.rerun()
        return
    r = stt["round"]
    st.subheader(f"Round {r} of {stt['total']}")
    done = {u["hospital"] for u in database()["updates"].find({"round": r})}
    st.dataframe(pd.DataFrame({"Hospital": HOSPITALS, "Update received": [h in done for h in HOSPITALS]}),
                 hide_index=True, width="stretch")
    st.caption("A hospital that does not send an update is treated as offline for this round.")
    left, right = st.columns(2)
    if left.button("Aggregate round (FedAvg)", type="primary", disabled=len(done) < 2):
        try:
            with st.spinner("Verifying hashes and combining updates..."), training_lock():
                aggregate_round(st.session_state["user"])
        except Exception as e:
            st.error(f"Aggregation failed: {e}")
            return
        flash(f"Round {r} aggregated. The new global model is available to all hospitals.")
        st.rerun()
    if right.button("Cancel training"):
        database()["fl_state"].delete_many({})
        database()["updates"].delete_many({})
        log("Cancelled training")
        st.rerun()


def prediction():
    st.header("Patient prediction")
    out = need_model()
    if out is None:
        return
    mine_hospital = st.session_state.get("hospital")
    if not mine_hospital:
        st.warning("Your account is not linked to a hospital. Register a new doctor account and choose a hospital.")
        return
    st.write(f"Hospital: **{mine_hospital}**")
    mode = st.radio("Patient data", ["Choose a patient of this hospital", "Enter a new patient"], horizontal=True)
    if mode == "Choose a patient of this hospital":
        rows = np.where(own_test == mine_hospital)[0]
        if len(rows) == 0:
            st.info("No test patients for this hospital.")
            return
        info = {r["patient_id"]: r["patient_name"] for r in private(mine_hospital).find({}, {"_id": 0})}
        i = st.selectbox("Patient", rows.tolist(), format_func=lambda k: f"{id_test[k]} - {info.get(id_test[k], '')}")
        row = X_raw.iloc[[i]]
        label = f"{id_test[i]} ({info.get(id_test[i], '')})"
        actual = "Mesothelioma" if y_test[i] == 1 else "Healthy"
        st.dataframe(row, hide_index=True)
    else:
        label = st.text_input("Patient ID", "New patient")
        fields = st.columns(4)
        values = {c: fields[n % 4].number_input(c, value=float(defaults[c]), key=f"new_{c}") for n, c in enumerate(X_raw.columns)}
        row = pd.DataFrame([values])
        actual = "Unknown (new patient)"

    p, source = None, "Calculated inside the Streamlit app."
    if "API_URL" in st.secrets:
        try:
            reply = requests.post(st.secrets["API_URL"].rstrip("/") + "/predict", json=row.astype(float).iloc[0].to_dict(), timeout=90)
            reply.raise_for_status()
            p, source = float(reply.json()["probability"]), "Prediction received from the Flask backend API."
        except (requests.RequestException, KeyError, ValueError):
            st.warning("Flask API did not respond, so the app calculated the prediction itself.")
    if p is None:
        p = float(predict_proba(out["w"], scaler.transform(row))[0])
    st.caption(source)
    result = "Mesothelioma" if p >= 0.5 else "Healthy"
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", result)
    c2.metric("Probability of mesothelioma", f"{p:.1%}")
    c3.metric("Actual diagnosis", actual)

    if st.button("Save prediction to record"):
        database()["predictions"].insert_one({"Time": stamp(), "Doctor": st.session_state["user"], "Hospital": mine_hospital,
                                       "Patient": label, "Prediction": result, "Probability": round(p, 3)})
        log(f"Saved prediction for {label}: {result}")
    mine = list(database()["predictions"].find({"Doctor": st.session_state["user"]}, {"_id": 0}))
    if mine:
        st.subheader("My saved predictions")
        st.dataframe(pd.DataFrame(mine), hide_index=True, width="stretch")


def local_training(me):
    st.subheader("Federated round")
    stt = fl_state()
    if not stt:
        st.info("The admin has not started training yet.")
        return
    if stt["status"] == "finished":
        st.success(f"Training finished after {stt['total']} rounds. The final global model is received.")
        return
    r = stt["round"]
    st.write(f"Round **{r} of {stt['total']}**. Global model received: version {r - 1}"
             + (" (starting point)" if r == 1 else "") + ".")
    if database()["updates"].find_one({"round": r, "hospital": me}):
        st.success("Your update for this round is sent. Waiting for the admin to aggregate.")
        return
    tamper = st.checkbox("Demo: tamper with my update before sending")
    if st.button("Train locally and send update", type="primary"):
        try:
            with st.spinner("Training and saving the hash on the blockchain..."), training_lock():
                submit_update(me, tamper)
        except Exception as e:
            st.error(f"Update not sent: {e}")
            return
        flash(f"Update sent: {X_train.shape[1] + 1} numbers, 0 patient rows.")
        st.rerun()


def my_training():
    st.header("My hospital: local training and global model")
    me = st.session_state["user"]
    show_flash()
    local_training(me)
    out = need_model()
    if out is None:
        return
    mine = np.where(own_test == me)[0]
    if len(mine) == 0:
        st.info("Upload your data first and ask the admin to train.")
        return
    p = predict_proba(out["w"], X_test[mine])
    pred = (p >= 0.5).astype(int)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training patients (private)", int((own_train == me).sum()))
    c2.metric("Patient rows sent to server", 0)
    c3.metric("Numbers sent to server", X_train.shape[1] + 1)
    c4.metric("Global model accuracy on my patients", f"{(pred == y_test[mine]).mean():.1%}")
    alone = out["alone"].get(f"{me} alone")
    if alone is not None:
        st.write(f"Accuracy of a model trained only on my data: **{alone:.1%}**")
    st.caption(f"Global model received (trained {out['time']}). Each round starts from the global model, "
               "trains on my private data, and sends back only the updated weights.")
    st.subheader("My updates on the ledger")
    mine_ledger = out["ledger"][out["ledger"]["Hospital"] == me]
    st.dataframe(mine_ledger.assign(Previous=mine_ledger["Previous"].str[:16], Hash=mine_ledger["Hash"].str[:16]),
                 hide_index=True, width="stretch")
    st.subheader("Predictions by the global model for my test patients")
    info = {r["patient_id"]: r["patient_name"] for r in private(me).find({}, {"_id": 0})}
    st.dataframe(pd.DataFrame({"Patient": [id_test[k] for k in mine], "Name": [info.get(id_test[k], "") for k in mine],
                               "Prediction": np.where(pred == 1, "Mesothelioma", "Healthy"),
                               "Probability": p.round(3),
                               "Actual": np.where(y_test[mine] == 1, "Mesothelioma", "Healthy")}),
                 hide_index=True, width="stretch")


def ledger_page():
    st.header("Blockchain ledger")
    out = need_model()
    if out is None:
        return
    ledger = out["ledger"]
    if chain_intact(ledger):
        st.success("Hash chain intact: every entry links to the hash of the entry before it.")
    else:
        st.error("Hash chain broken.")
    if (ledger["Status"] != "Verified").any():
        st.error("Tampered updates found. Rejected updates were left out of FedAvg.")
    hospital = st.selectbox("Filter by hospital", ["All"] + HOSPITALS)
    view = ledger if hospital == "All" else ledger[ledger["Hospital"] == hospital]
    view = view.assign(Previous=view["Previous"].str[:16], Hash=view["Hash"].str[:16])
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"Tx": st.column_config.LinkColumn("Sepolia transaction")})
    if chain():
        st.write(f"[Smart contract on Sepolia](https://sepolia.etherscan.io/address/{st.secrets['CONTRACT_ADDRESS']})")
    else:
        st.info("Blockchain secrets are not set, so hashes are checked against MongoDB only.")


def compliance():
    st.header("Privacy and compliance")
    out = need_model()
    if out is None:
        return
    ledger, final = out["ledger"], out["history"].iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Patient rows sent to aggregator", 0)
    c2.metric("Numbers shared per update", X_train.shape[1] + 1)
    c3.metric("Updates logged on ledger", len(ledger))

    verified = (ledger["Status"] == "Verified").all() or out["settings"]["Verification"]
    close = out["central"]["Accuracy"] - final["Accuracy"] <= 0.05
    checks = pd.DataFrame([
        ["R1 Raw data stays at the hospital", True, "Only weight vectors leave; names and phone stay in a private store"],
        ["R2 Updates combined into one model", True, "FedAvg weighted by sample count"],
        ["R3 Every update logged and verified", verified, "SHA-256 hash chain checked each round"],
        ["R4 Role-based access", True, "Registered users, hashed passwords, admin approval"],
        ["R5 De-identified data", True, "Synthetic data, no real patients"],
        ["R6 Performance reported", close, "Federated accuracy within 5% of centralized"],
    ], columns=["Requirement", "Passed", "Evidence"])
    st.subheader("Requirement traceability")
    st.dataframe(checks, hide_index=True, width="stretch")

    st.subheader("Legal principles")
    st.dataframe(pd.DataFrame([
        ["HIPAA (USA)", "Minimum necessary data", "Patient rows never leave the hospital"],
        ["GDPR (EU)", "Data minimisation and accountability", "Only weights shared, audit trail on ledger"],
        ["DPDP Act (India)", "Purpose limitation and security safeguards", "Role-based access and tamper detection"],
    ], columns=["Law", "Principle", "How the system meets it"]), hide_index=True, width="stretch")


def flower_results():
    st.header("Flower framework results")
    runs = list(database()["flower_runs"].find({}, {"_id": 0}).sort("run", -1))
    if not runs:
        st.info("No Flower run yet. Run flower_fl.py in GitHub Codespaces (python flower_fl.py) and paste MONGO_URI when asked.")
        return
    latest = runs[0]
    rounds = pd.DataFrame(latest["rounds"]).set_index("round")
    st.caption(f"Latest run: {latest['run']}. One Flower server and 3 hospital clients, FedAvg strategy.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rounds", len(rounds))
    c2.metric("Final accuracy", f"{rounds['accuracy'].iloc[-1]:.3f}")
    c3.metric("Final recall", f"{rounds['recall'].iloc[-1]:.3f}")
    st.line_chart(rounds[["accuracy", "recall"]])
    st.subheader("All Flower runs")
    st.dataframe(pd.DataFrame([{"Run": r["run"], "Rounds": len(r["rounds"]), "Final accuracy": round(r["rounds"][-1]["accuracy"], 3),
                                "Final recall": round(r["rounds"][-1]["recall"], 3)} for r in runs]),
                 hide_index=True, width="stretch")


def event_log():
    st.header("Event log")
    events = list(database()["events"].find({}, {"_id": 0}))
    st.dataframe(pd.DataFrame(events[::-1]), hide_index=True, width="stretch")


import ui

ui.style()
if "user" not in st.session_state:
    login()
    st.stop()

role = st.session_state["role"]
menu = PAGES[role] + ["My profile"]
page = ui.sidebar(menu)
who, out_button = st.columns([4, 1])
who.markdown(f"**👤 {st.session_state['user']}** · {role}")
if out_button.button("Log out"):
    log("Logged out")
    st.session_state.clear()
    st.rerun()
st.divider()
if page != "Dashboard":
    st.markdown('<div class="kicker">WORKSPACE</div>', unsafe_allow_html=True)
if page in ("Dashboard", "Training", "My training"):
    ui.progress(database())
    ui.live(database())
if page in ("Training", "Prediction", "Ledger", "Compliance", "My training"):
    data = load_data()
    if data is None:
        st.info("At least 2 hospitals must upload the latest data format (with patient_id) first.")
        st.stop()
    X_train, X_test, y_train, y_test, X_raw, scaler, defaults, own_train, own_test, id_test = data
    HOSPITALS[:] = sorted(set(own_train))
if page == "My profile":
    ui.profile(database(), log)
else:
    {"Upload data": upload, "Dashboard": dashboard, "Approvals": approvals, "Training": training,
     "My training": my_training, "Prediction": prediction, "Ledger": ledger_page,
     "Compliance": compliance, "Flower results": flower_results, "Event log": event_log}[page]()
if page == "Approvals":
    ui.reset_requests(database(), log)
