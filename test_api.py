import pandas as pd
import requests

URL = "http://127.0.0.1:5000"
print("Metrics:", requests.get(URL + "/metrics", timeout=60).json())

table = pd.read_excel("hospital1_data.xlsx")
table = table.drop(columns=["patient_id", "patient_name", "phone", "weight_kg", "class of diagnosis",
                            "diagnosis method"], errors="ignore")
for n in range(3):
    reply = requests.post(URL + "/predict", json=table.iloc[n].to_dict(), timeout=60)
    print(f"Patient {n + 1}:", reply.json())
