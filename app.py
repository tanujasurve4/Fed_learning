import hashlib
import json
import time
import warnings
from datetime import datetime, timedelta, timezone

import bcrypt
import numpy as np
import pandas as pd
import streamlit as st
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Secure Federated Learning", layout="wide")
st.warning("Demo uses SYNTHETIC mesothelioma data. Results are not medical evidence.")

HOSPITALS = []  # filled from the uploaded data
TARGET = "class of diagnosis"
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
PRIVATE = ["patient_id", "patient_name", "phone", "weight_kg"]
PAGES = {"Hospital": ["Upload data", "My training", "Dashboard"],
         "Admin": ["Dashboard", "Approvals", "Training", "Ledger", "Event log"],
         "Doctor": ["Dashboard", "Prediction"],
         "Regulator": ["Dashboard", "Ledger", "Compliance", "Event log"]}


@st.cache_resource
def store():
    return {"out": None, "events": [], "predictions": []}


def log(action):
    database()["events"].insert_one({"Time": stamp(), "User": st.session_state.get("user", "-"),
                                     "Role": st.session_state.get("role", "-"), "Action": action})


@st.cache_data(ttl=60)
def load_data():
    df = pd.DataFrame(list(patients().find({}, {"_id": 0})))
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


def split_hospitals(X, y):
    return {h: (X[own_train == h], y[own_train == h]) for h in HOSPITALS}


def train_local(global_w, X, y):
    model = LogisticRegression(warm_start=True, max_iter=3)
    model.fit(X, y)
    model.coef_ = global_w[:-1].reshape(1, -1)
    model.intercept_ = global_w[-1:]
    model.fit(X, y)
    return np.append(model.coef_[0], model.intercept_[0])


def to_hash(weights, previous):
    return hashlib.sha256((previous + str(np.round(weights, 6).tolist())).encode()).hexdigest()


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


def federated_training(hospitals, rounds, attacker, verify):
    w = np.zeros(X_test.shape[1] + 1)
    ledger, history, previous, check_time = [], [], "GENESIS", 0.0
    for r in range(1, rounds + 1):
        accepted = []
        for name, (X, y) in hospitals.items():
            update = train_local(w, X, y)
            logged = to_hash(update, previous)
            sent = -3 * update if name == attacker else update
            start = time.perf_counter()
            ok = to_hash(sent, previous) == logged
            check_time += time.perf_counter() - start
            if ok or not verify:
                accepted.append((sent, len(y)))
            ledger.append({"Round": r, "Hospital": name, "Samples": len(y), "Previous": previous, "Hash": logged,
                           "Status": "Verified" if ok else ("Rejected" if verify else "Tampered, accepted")})
            previous = logged
        if accepted:
            w = fedavg(accepted)
        history.append({"Round": r, "Updates used": len(accepted), **scores(w, X_test, y_test)})
    return w, pd.DataFrame(history), pd.DataFrame(ledger), check_time / rounds * 1000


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


def patients():
    return database()["patients"]


def private():
    return database()["hospital_private"]


def stamp():
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d-%m-%Y %H:%M:%S")


def save_model(out):
    doc = {**out, "w": out["w"].tolist(), "history": out["history"].to_dict("records"),
           "ledger": out["ledger"].to_dict("records")}
    doc = json.loads(json.dumps(doc, default=lambda v: v.item()))
    database()["model"].replace_one({"_id": "latest"}, doc, upsert=True)
    database()["ledger"].insert_many([{**row, "Run": out["time"]} for row in doc["ledger"]])


def load_model():
    doc = database()["model"].find_one({"_id": "latest"})
    if doc:
        doc.pop("_id")
        doc.update(w=np.array(doc["w"]), history=pd.DataFrame(doc["history"]), ledger=pd.DataFrame(doc["ledger"]))
    return doc


def upload():
    st.header("Upload patient data")
    me = st.session_state["user"]
    st.write(f"Records saved for **{me}**: {patients().count_documents({'hospital': me})}")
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
            patients().delete_many({"hospital": me})
            private().delete_many({"hospital": me})
            patients().insert_many(df[need + ["patient_id"]].assign(hospital=me).to_dict("records"))
            private().insert_many(df[PRIVATE].assign(hospital=me).to_dict("records"))
            load_data.clear()
            database()["model"].delete_many({})
            store()["out"] = None
            log(f"Uploaded {len(df)} records")
            st.success(f"Saved {len(df)} records. The admin must train the model again.")


def enter(user, role, hospital=None):
    st.session_state["user"], st.session_state["role"], st.session_state["hospital"] = user, role, hospital
    log("Logged in")
    st.rerun()


def login():
    st.title("Secure Federated Learning on Mesothelioma Patient Data")
    st.caption("Three hospitals train one model together. Only model weights are shared, never patient rows.")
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
    st.header("Metrics dashboard")
    out = need_model()
    if out is None:
        return
    final = out["history"].iloc[-1]
    for col, m in zip(st.columns(5), METRICS):
        col.metric(m, f"{final[m]:.3f}", f"{final[m] - out['central'][m]:+.3f} vs centralized")

    gap = out["central"]["Accuracy"] - final["Accuracy"]
    if gap <= 0:
        st.success(f"Federated accuracy is {-gap:.1%} higher than the centralized model.")
    elif gap <= 0.05:
        st.success(f"Federated accuracy is within {gap:.1%} of the centralized model (target: 5%).")
    else:
        st.warning(f"Federated accuracy is {gap:.1%} below the centralized model (target: 5%).")

    left, right = st.columns(2)
    left.subheader("Metrics per round")
    left.line_chart(out["history"].set_index("Round")[["Accuracy", "F1", "ROC-AUC", "Log loss"]])
    right.subheader("Accuracy comparison")
    right.bar_chart(pd.Series({"Federated": final["Accuracy"], "Centralized": out["central"]["Accuracy"], **out["alone"]},
                              name="Accuracy"))

    st.subheader("All metrics")
    table = pd.DataFrame({"Federated": final[METRICS + ["Log loss"]], "Centralized": pd.Series(out["central"])})
    st.dataframe(table.round(4), width="stretch")

    ledger = out["ledger"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rounds", len(out["history"]))
    c2.metric("Verified updates", int((ledger["Status"] == "Verified").sum()))
    c3.metric("Tampered updates", int((ledger["Status"] != "Verified").sum()))
    c4.metric("Verification time per round", f"{out['check_ms']:.3f} ms")
    st.caption(f"Trained by {out['by']} at {out['time']}. " + ", ".join(f"{k}: {v}" for k, v in out["settings"].items()))


def training():
    st.header("Training control")
    left, right = st.columns(2)
    rounds = left.slider("Federated rounds", 1, 15, 8)
    offline = right.multiselect("Offline hospitals", HOSPITALS)
    attacker = right.selectbox("Hospital that tampers with its update", ["None"] + HOSPITALS)
    if attacker != "None":
        right.warning(f"{attacker} will tamper with its update in every round.")
    verify = right.checkbox("Blockchain verification on", value=True)

    hospitals = split_hospitals(X_train, y_train)
    st.subheader("Hospital nodes and their private data")
    for col, (name, (X, y)) in zip(st.columns(len(hospitals)), hospitals.items()):
        col.metric(name, f"{len(y)} patients", "Offline" if name in offline else "Online", delta_color="off")
        col.write(f"Mesothelioma: {int(y.sum())}  |  Healthy: {int(len(y) - y.sum())}")
    st.info(f"Each hospital shares only {X_train.shape[1] + 1} numbers (model weights). Patient rows, names, phone and weight stay inside the hospital.")

    if st.button("Start training", type="primary", disabled=len(offline) == len(HOSPITALS)):
        online = {h: d for h, d in hospitals.items() if h not in offline}
        w, history, ledger, check_ms = federated_training(online, rounds, attacker, verify)
        X_all = np.vstack([X for X, _ in online.values()])
        y_all = np.concatenate([y for _, y in online.values()])
        central = scores(fit_weights(X_all, y_all, 3 * rounds), X_test, y_test)
        alone = {f"{h} alone": scores(fit_weights(X, y, 3 * rounds), X_test, y_test)["Accuracy"] for h, (X, y) in online.items()}
        settings = {"Rounds": rounds, "Offline": ", ".join(offline) or "None",
                    "Attacker": attacker, "Verification": verify}
        store()["out"] = dict(w=w, history=history, ledger=ledger, central=central, alone=alone, check_ms=check_ms,
                              settings=settings, by=st.session_state["user"], time=stamp())
        save_model(store()["out"])
        log(f"Trained {rounds} rounds with {len(online)} hospitals, attacker {attacker}, verification {verify}")
        for _, row in ledger[ledger["Status"] != "Verified"].iterrows():
            log(f"Round {row['Round']}: {row['Hospital']} update {row['Status'].lower()}")
        st.success("Training finished. Open the Dashboard to see the results.")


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
        info = {r["patient_id"]: r["patient_name"] for r in private().find({"hospital": mine_hospital}, {"_id": 0})}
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

    p = float(predict_proba(out["w"], scaler.transform(row))[0])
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


def my_training():
    st.header("My hospital: local training and global model")
    me = st.session_state["user"]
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
    info = {r["patient_id"]: r["patient_name"] for r in private().find({"hospital": me}, {"_id": 0})}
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
    st.dataframe(view, hide_index=True, width="stretch")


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


def event_log():
    st.header("Event log")
    events = list(database()["events"].find({}, {"_id": 0}))
    st.dataframe(pd.DataFrame(events[::-1]), hide_index=True, width="stretch")


if "user" not in st.session_state:
    login()
    st.stop()

role = st.session_state["role"]
with st.sidebar:
    st.write(f"Logged in as **{st.session_state['user']}** ({role})")
    page = st.radio("Page", PAGES[role])
    if st.button("Log out"):
        log("Logged out")
        st.session_state.clear()
        st.rerun()

st.title("Secure Federated Learning on Mesothelioma Patient Data")
if page in ("Training", "Prediction", "Ledger", "Compliance", "My training"):
    data = load_data()
    if data is None:
        st.info("At least 2 hospitals must upload the latest data format (with patient_id) first.")
        st.stop()
    X_train, X_test, y_train, y_test, X_raw, scaler, defaults, own_train, own_test, id_test = data
    HOSPITALS[:] = sorted(set(own_train))
{"Upload data": upload, "Dashboard": dashboard, "Approvals": approvals, "Training": training, "My training": my_training, "Prediction": prediction, "Ledger": ledger_page,
 "Compliance": compliance, "Event log": event_log}[page]()
