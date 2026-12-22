# Secure Federated Learning for Healthcare Data

Final-year BE project, Group B 06, AVCOE Sangamner. Guide: Dr. G. D. Puri.

**Live app:** https://fedlearning-vr6t3jbevaxpc9fbtubeuf.streamlit.app/

## What is this project?

Hospitals cannot share patient records. So in this project:

- Each hospital trains a model on its **own** data.
- Only the model **weights** (numbers) are sent to the server, never patient data.
- The server combines the weights into one **global model** and sends it back.
- Every update is checked with a hash, so a changed update is **rejected**.

> The demo uses **synthetic** (not real) data.

## Features

- Federated learning in rounds (FedAvg)
- Patient names and phone numbers stay private at the hospital
- Tamper detection with a SHA-256 hash ledger
- Login and register with 4 roles: Admin, Hospital, Doctor, Regulator
- Doctors predict only for patients of their own hospital
- Everything is saved in MongoDB
- Flower framework demo

## Technology

- Python, Streamlit
- scikit-learn (Logistic Regression), NumPy, pandas
- MongoDB Atlas
- bcrypt (passwords), SHA-256 (hash ledger)
- Flower (`flwr`) for the federated demo

## How it works

1. Hospitals, doctors and regulators **register**. The admin **approves**.
2. Each hospital **uploads** its data.
3. Admin **starts training**.
4. Each hospital presses **Train locally and send update**.
5. Admin presses **Aggregate round**. The global model improves.
6. Repeat for every round. Then doctors **predict** with the global model.

## Roles

| Role | What they do |
|---|---|
| Admin | Approves users, starts training, aggregates |
| Hospital | Uploads data, trains locally |
| Doctor | Predicts for patients of their hospital |
| Regulator | Checks ledger and compliance |

## Run it

1. `pip install -r requirements.txt`
2. Add `MONGO_URI` and `ADMIN_PASSWORD` in `.streamlit/secrets.toml`
3. `streamlit run app.py`

Flower demo: `pip install flwr==1.47.0` and `python flower_fl.py`

## Files

- `app.py`: the app
- `flower_fl.py`: Flower demo
- `hospital1_data.xlsx`, `hospital2_data.xlsx`, `hospital3_data.xlsx`: synthetic data
- `requirements.txt`: libraries
