"""Run inside backend with python smoke_test.py; no external services needed."""
import os
os.environ.pop("MONGO_URI",None)
os.environ.pop("GEMINI_API_KEY",None)
import main
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
# Override dotenv-loaded variables for offline smoke test.
os.environ.pop("MONGO_URI",None)
os.environ.pop("GEMINI_API_KEY",None)
with TestClient(main.app) as c:
    s=c.get("/api/status").json(); i=s["test_start"]
    assert s["records"]==2904
    d=c.get("/api/dashboard",params={"index":i}).json()
    assert len(d["forecasts"])==3 and d["index"]==i
    assert c.get("/api/dashboard",params={"index":i,"percentile":60,"offset":10}).status_code==200
    assert c.get("/api/dashboard",params={"index":0}).status_code==400
    ref=pd.read_csv(main.DATA/"thermal_results_hourly.csv")
    r=main.thermal_history(ref.load_kwh,ref.temperature,s["rating_kw"])
    assert np.allclose(r[:,1],ref.hot_spot)
    assert np.allclose(r[:,0],ref.top_oil)
    assert np.allclose(r[:,2],ref.faa)
    assert c.post("/api/snapshots",json={"index":i}).status_code==503
    assert c.post("/api/assistant",json={"index":i,"question":"Explain load"}).status_code==503
    assert c.post("/api/retrain",json={"index":i+5}).status_code==200
    assert c.get("/api/dashboard",params={"index":i+5}).json()["adapted"]
    assert not c.get("/api/dashboard",params={"index":i}).json()["adapted"]
    print("PASS: baseline metrics, forecast, thermal equivalence, scenario, replay, retraining, disconnected services")
    print(c.get("/api/evaluation").json())
