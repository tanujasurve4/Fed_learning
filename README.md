# Secure Federated Learning for Healthcare Data

Final-year BE project, Group B 06, AVCOE Sangamner. Guide: Dr. G. D. Puri.

**Live app:** https://fedlearning-vr6t3jbevaxpc9fbtubeuf.streamlit.app/

## What is this project?

Hospitals cannot share patient records. So in this project:

- Each hospital trains a model on its **own** data.
- Only the model **weights** (numbers) are sent as updates, never patient rows.
- The server combines the weights into one **global model**.
- Every update is checked with a hash, so a changed update is **rejected**.

> The demo uses **synthetic** (not real) data. Results are not medical evidence.

## Features

- Federated learning in rounds (FedAvg)
- Separate MongoDB database for each hospital
- Patient names and phone numbers are never used for training
- Tamper detection with a SHA-256 hash chain
- Update hashes saved and verified on the Ethereum Sepolia blockchain
- Login and register with 4 roles, and admin approval
- Forgot password with admin approval
- Doctors predict only for patients of their own hospital
- Flask API for predictions
- Flower framework demo

## Technology

| Technology | Purpose |
|---|---|
| Python, scikit-learn (Logistic Regression), NumPy, pandas | Model |
| Streamlit | User interface |
| Flask | Prediction API |
| MongoDB Atlas | Database |
| Solidity, Web3, Sepolia | Smart contract for hashes |
| bcrypt, SHA-256 | Passwords and hash chain |
| Flower (`flwr`) | Federated learning demo |

## How it works

1. Hospitals, doctors and regulators **register**. The admin **approves**.
2. Each hospital **uploads** its data.
3. The admin **starts training**.
4. Each hospital presses **Train locally and send update**. The hash goes to the blockchain.
5. The admin presses **Aggregate round**. Hashes are checked and the global model is updated.
6. Repeat for every round. Then doctors **predict** with the global model.

## Roles

| Role | What they do |
|---|---|
| Admin | Approves users, starts training, aggregates |
| Hospital | Uploads data, trains locally |
| Doctor | Predicts for patients of their hospital |
| Regulator | Checks ledger, compliance and event log |

## Smart contract

`HashLedger.sol` is deployed on the Sepolia test network:
[`0x29CaF67Ca3983BFeb32AF9E405CB3Fc6182F163C`](https://sepolia.etherscan.io/address/0x29CaF67Ca3983BFeb32AF9E405CB3Fc6182F163C)

## Run it

1. `pip install -r requirements.txt`
2. Create `.streamlit/secrets.toml` (never upload this file):

```toml
MONGO_URI = "your_mongodb_link"
ADMIN_PASSWORD = "your_admin_password"
RPC_URL = "your_sepolia_rpc_link"
CONTRACT_ADDRESS = "your_contract_address"
PRIVATE_KEY = "your_test_wallet_private_key"
API_URL = "your_flask_api_link"   # optional
```

3. `streamlit run app.py`

**Flask API:** `pip install flask gunicorn`, set the `MONGO_URI` environment variable, then `gunicorn api:app`.
Endpoints: `GET /metrics` and `POST /predict`.

**Flower demo:** `pip install flwr==1.47.0`, then `python flower_fl.py`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Main app |
| `ui.py` | Design and forgot password |
| `api.py` | Flask backend |
| `HashLedger.sol` | Smart contract |
| `flower_fl.py` | Flower demo |
| `hospital1_data.xlsx` to `hospital3_data.xlsx` | Synthetic data |
| `requirements.txt` | Libraries |
| `.streamlit/config.toml` | Colors |

## Limitations

- The data is synthetic.
- The hospital databases are separate but on one MongoDB cluster, so this is a simulation of separate hospitals.
