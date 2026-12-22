# Secure Federated Learning Model for Distributed Healthcare Data

Three hospitals train one model together. Only model weights are shared, never patient records.

**Live app:** https://fedlearning-vr6t3jbevaxpc9fbtubeuf.streamlit.app/

> The data used here is **synthetic**. Results are not medical evidence.

## Features
- Register, login and admin approval (Admin, Hospital, Doctor, Regulator)
- Separate MongoDB database for each hospital
- Local training at each hospital, combined with FedAvg
- SHA-256 hash chain to detect tampered updates
- Doctor predictions using the global model
- Flower framework demo (`flower_fl.py`)

## How it works
1. Each hospital uploads its data.
2. The admin starts training.
3. Each hospital trains locally and sends only the weights.
4. The admin combines the updates into a global model.
5. Doctors use the global model for prediction.

## Run
The app needs `MONGO_URI` and `ADMIN_PASSWORD` in Streamlit Secrets.

```
pip install -r requirements.txt
streamlit run app.py
```

## Smart contract
`HashLedger.sol` saves and verifies update hashes. Test it in Remix IDE. It is not yet connected to the app.
