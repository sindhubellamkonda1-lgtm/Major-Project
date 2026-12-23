import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
"""Batch 11A: FastAPI, forecasting, thermal model, MongoDB and Gemini.
All runtime backend code is in this file. Historical replay, not live telemetry.
"""
from pathlib import Path
from datetime import datetime, timezone
from contextlib import asynccontextmanager
import argparse
import json
import os
import threading
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import smtplib
from email.message import EmailMessage
import io
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler
import joblib
import httpx

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent
DATA = PROJECT_ROOT / "transformer_forecast"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)
try:
    from dotenv import load_dotenv
    load_dotenv(BASE / ".env")
except ImportError:
    pass
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

LOOKBACK = 24
HORIZONS = (1, 2, 3)
LIFE_HOURS = 180000
P = dict(R=5., oil=55., winding=25., tau_oil=180., tau_w=7., n=.8, m=.8)
lock = threading.RLock()
state = {}

def load_data():
    load = pd.read_csv(DATA / "transformer_combined_load_profile_hourly.csv")
    load["date_time"] = pd.to_datetime(load.date_time, utc=True)
    ref = pd.read_csv(DATA / "thermal_results_hourly.csv")
    ref["date_time"] = pd.to_datetime(ref.date_time, utc=True)
    df = load.merge(ref[["date_time", "temperature"]], on="date_time", validate="one_to_one")
    if len(df) != len(load):
        raise ValueError("Missing thermal ambient timestamps")
    weather = DATA / "london_weather_hourly.csv"
    if weather.exists():
        w = pd.read_csv(weather)
        w["date_time"] = pd.to_datetime(w.date_time, utc=True)
        df = df.merge(w[["date_time","humidity"]], on="date_time", how="left", validate="one_to_one")
        if df.humidity.isna().any():
            raise ValueError("Humidity gaps: supply complete timestamp-aligned weather CSV or remove it")
    df = df.sort_values("date_time").reset_index(drop=True)
    if df.isna().any().any() or not (df.date_time.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Missing values or non-hourly data")
    if not np.isfinite(df.select_dtypes("number")).all().all() or (df.load_kwh < 0).any():
        raise ValueError("Invalid numeric data")
    return df

def features(df):
    dt = df.date_time.dt
    hour = dt.hour.to_numpy()
    dow = dt.dayofweek.to_numpy()
    month = dt.month.to_numpy()
    season = np.select([np.isin(month,[12,1,2]),np.isin(month,[3,4,5]),np.isin(month,[6,7,8])],[0,1,2],default=3)
    vals = [df.load_kwh, np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
            np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),dow>=5,season,df.temperature]
    if "humidity" in df: vals.append(df.humidity)
    return np.column_stack(vals).astype(float)

def window(f, i):
    return f[i-LOOKBACK+1:i+1]

def tree_features(f, i, h):
    w = window(f,i)
    # Past observed meter/weather + calendar of future target, not future measured weather.
    future = f[i,1:7].copy()
    # Calendar computed from known timestamps, including future dates.
    t = state["df"].date_time.iloc[i] + pd.Timedelta(hours=h)
    future[:4] = [np.sin(2*np.pi*t.hour/24),np.cos(2*np.pi*t.hour/24),
                  np.sin(2*np.pi*t.dayofweek/7),np.cos(2*np.pi*t.dayofweek/7)]
    future[4] = int(t.dayofweek>=5)
    future[5] = 0 if t.month in (12,1,2) else 1 if t.month in (3,4,5) else 2 if t.month in (6,7,8) else 3
    return np.r_[w[:,0],w[-1,1:],future,w[:,0].mean(),w[:,0].max(),w[:,0].min(),w[:,7].mean()]

def thermal_step(k, ambient, previous=None):
    k = max(0.,float(k))
    oil_u = P["oil"]*((k*k*P["R"]+1)/(P["R"]+1))**P["n"]
    wind_u = P["winding"]*k**(2*P["m"])
    if previous is None: oil, wind = oil_u, wind_u
    else:
        oil = previous[0]+(oil_u-previous[0])*(1-np.exp(-60/P["tau_oil"]))
        wind = previous[1]+(wind_u-previous[1])*(1-np.exp(-60/P["tau_w"]))
    hs = ambient+oil+wind
    faa = np.exp(15000/383-15000/(hs+273))
    return (float(oil),float(wind)), float(ambient+oil),float(hs),float(faa)

def thermal_history(load, ambient, rated):
    previous = None
    total = 0.
    out = []
    for l,a in zip(load,ambient):
        previous, oil, hs, faa = thermal_step(l/rated,a,previous)
        total += faa
        out.append([oil,hs,faa,total/LIFE_HOURS*100,*previous])
    return np.asarray(out)

def train_bundle(cutoff):
    """cutoff is the last observed row, inclusive. No future targets."""
    f, loads = state["f"], state["loads"]
    bundle = {"cutoff":cutoff,"reg":{},"clf":{},"lstm":None,"scaler":None}
    for h in HORIZONS:
        ids = range(LOOKBACK-1, cutoff-h+1)
        X = np.stack([tree_features(f,i,h) for i in ids])
        y = loads[np.arange(LOOKBACK-1,cutoff-h+1)+h]
        reg = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=42)
        reg.fit(X,y)
        labels = (y > state["rated"]).astype(int)
        if XGBClassifier is not None and len(np.unique(labels))==2:
            clf = XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.06,random_state=42,n_jobs=2,
                    scale_pos_weight=max(1,(len(labels)-labels.sum())/max(1,labels.sum())),eval_metric="logloss")
        else:
            clf = RandomForestClassifier(n_estimators=100,max_depth=12,class_weight="balanced",random_state=42,n_jobs=2)
        clf.fit(X,labels)
        bundle["reg"][h],bundle["clf"][h]=reg,clf
    return bundle

def fit_lstm(bundle, epochs=30):
    # Optional TensorFlow module, intentionally trained with training-only scaling.
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    f, loads = state["f"], state["loads"]
    cutoff = bundle["cutoff"]
    scaler = MinMaxScaler().fit(f[:cutoff+1])
    fs = scaler.transform(f[:cutoff+1])
    ids = np.arange(LOOKBACK-1,cutoff)
    X = np.stack([window(fs,i) for i in ids])
    y = fs[ids+1,0]
    model = tf.keras.Sequential([tf.keras.Input(shape=(24,f.shape[1])),tf.keras.layers.LSTM(50),tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam",loss="mse")
    model.fit(X,y,epochs=epochs,batch_size=32,verbose=1,shuffle=False)
    bundle.update(lstm=model,scaler=scaler)

def predict(bundle, i):
    f = state["f"]
    result=[]
    for h in HORIZONS:
        X=tree_features(f,i,h)[None,:]
        reg=bundle["reg"][h]
        load=float(reg.predict(X)[0])
        name="Gradient boosting"
        if h==1 and bundle["lstm"] is not None:
            scaler=bundle["scaler"]
            w=scaler.transform(window(f,i))
            y=float(bundle["lstm"](w[None,:,:],training=False).numpy().ravel()[0])
            load=(y-scaler.min_[0])/scaler.scale_[0]
            name="LSTM"
        clf=bundle["clf"][h]
        probs=clf.predict_proba(X)[0]
        classes=list(clf.classes_)
        probability=float(probs[classes.index(1)]) if 1 in classes else 0.
        result.append((max(0.,load),probability,name,type(clf).__name__))
    return result

def regression_metrics(y,p):
    y,p=np.asarray(y),np.asarray(p)
    nonzero=np.abs(y)>1e-9
    return {"rmse":float(np.sqrt(np.mean((y-p)**2))),"mae":float(np.mean(np.abs(y-p))),
            "mape":float(np.mean(np.abs((y[nonzero]-p[nonzero])/y[nonzero]))*100)}

def evaluation(bundle):
    y=state["loads"]; start=state["test_start"]
    rows=[]
    obs=thermal_history(y,state["df"].temperature.to_numpy(),state["rated"])
    predicted_paths={}
    for h in HORIZONS:
        ids=np.arange(start-1,len(y)-h)
        X=np.stack([tree_features(state["f"],i,h) for i in ids])
        p=bundle["reg"][h].predict(X)
        if h==1 and bundle["lstm"] is not None:
            scaler=bundle["scaler"]
            Xl=np.stack([scaler.transform(window(state["f"],i)) for i in ids])
            p=(bundle["lstm"].predict(Xl,verbose=0).ravel()-scaler.min_[0])/scaler.scale_[0]
        p=np.maximum(0,p)
        predicted_paths[h]=p
        hs_pred=[]; faa_pred=[]
        for j,i in enumerate(ids):
            prev=tuple(obs[i,4:6]); ambient=float(state["df"].temperature.iloc[i])
            for step in range(1,h+1):
                prev,_,hs,faa=thermal_step(predicted_paths[step][j]/state["rated"],ambient,prev)
            hs_pred.append(hs); faa_pred.append(faa)
        hs_actual=obs[ids+h,1]
        actual=y[ids+h]; pred_class=bundle["clf"][h].predict(X)
        true_class=(actual>state["rated"]).astype(int)
        tn,fp,fn,tp=confusion_matrix(true_class,pred_class,labels=[0,1]).ravel()
        rows.append({"horizon":h,"samples":len(ids), "regressor":"LSTM" if h==1 and bundle["lstm"] is not None else "Gradient boosting",
                     "classifier":type(bundle["clf"][h]).__name__, **regression_metrics(actual,np.maximum(0,p)),
                     "persistence_rmse":regression_metrics(actual,y[ids])["rmse"],
                     "hotspot_mae_c":float(np.mean(np.abs(np.asarray(hs_pred)-hs_actual))),
                     "peak_hotspot_pred_c":float(np.max(hs_pred)),
                     "peak_hotspot_actual_c":float(np.max(hs_actual)),
                     "forecast_faa_mean":float(np.mean(faa_pred)),
                     "actual_faa_mean":float(np.mean(obs[ids+h,2])),
                     "precision":float(precision_score(true_class,pred_class,zero_division=0)),
                     "recall":float(recall_score(true_class,pred_class,zero_division=0)),
                     "f1":float(f1_score(true_class,pred_class,zero_division=0)),
                     "far":float(fp/max(1,fp+tn)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)})
    return rows

def initialize():
    df=load_data(); f=features(df); loads=f[:,0]; n=len(df)
    train_end=int(n*.7)-1
    state.update(df=df,f=f,loads=loads,train_end=train_end,test_start=int(n*.85),
                 rated=float(np.quantile(loads[:train_end+1],.85)),adapted=None)
    baseline=train_bundle(train_end)
    # Only load locally generated trusted files, and validate dataset feature dimensions.
    if (MODELS/"lstm.keras").exists() and (MODELS/"lstm_scaler.joblib").exists():
        import tensorflow as tf
        meta=joblib.load(MODELS/"lstm_scaler.joblib")
        import hashlib
        signature=hashlib.sha256(f[:train_end+1].tobytes()).hexdigest()
        if meta["signature"]!=signature: raise ValueError("Saved LSTM data differs. Retrain with --train-lstm.")
        baseline.update(lstm=tf.keras.models.load_model(MODELS/"lstm.keras"),scaler=meta["scaler"])
    state["baseline"]=baseline
    state["evaluation"]=evaluation(baseline)
    (MODELS/"evaluation.json").write_text(json.dumps(state["evaluation"],indent=2))
    state["mongo"]=None
    state["db_message"]="Not configured; dashboard works without persistence"
    uri=os.getenv("MONGO_URI")
    if uri:
        try:
            from pymongo import MongoClient
            client=MongoClient(uri,serverSelectionTimeoutMS=2500)
            client.admin.command("ping")
            state["mongo"]=client[os.getenv("MONGO_DB","transformer_monitor")]
            state["db_message"]="Connected"
        except Exception:
            state["db_message"]="MongoDB unavailable; check URI/network"
    print("Ready:",len(df),"hours; rating",state["rated"],"kW")

def fetch_weather_for_load(df):
    local = pd.to_datetime(df["date_time"], errors="raise")
    if getattr(local.dt, "tz", None) is not None:
        local = local.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    else:
        local = pd.to_datetime(local)
    start = local.min().strftime("%Y-%m-%d")
    end = local.max().strftime("%Y-%m-%d")
    latitude = float(os.getenv("WEATHER_LATITUDE", "18.187629"))
    longitude = float(os.getenv("WEATHER_LONGITUDE", "79.346433"))
    timezone = os.getenv("WEATHER_TIMEZONE", "Asia/Kolkata")
    response = httpx.get("https://archive-api.open-meteo.com/v1/archive",
                         params={"latitude":latitude,"longitude":longitude,"start_date":start,"end_date":end,
                                 "hourly":"temperature_2m,relative_humidity_2m","timezone":timezone},
                         timeout=90)
    response.raise_for_status()
    payload=response.json()
    weather=pd.DataFrame({"date_time":pd.to_datetime(payload["hourly"]["time"]),
                          "temperature":payload["hourly"]["temperature_2m"],
                          "humidity":payload["hourly"]["relative_humidity_2m"]})
    weather[["temperature","humidity"]] = weather[["temperature","humidity"]].apply(pd.to_numeric,errors="coerce").ffill().bfill()
    if weather[["temperature","humidity"]].isna().any().any():
        raise ValueError("Weather service returned incomplete temperature/humidity data")
    return weather

@asynccontextmanager
async def lifespan(app):
    initialize()
    yield
    if state.get("mongo") is not None: state["mongo"].client.close()

app=FastAPI(title="Transformer Health Monitor | Batch 11A",version="2.0",lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],allow_methods=["GET","POST"],allow_headers=["*"])

def check_index(i):
    if not state["test_start"] <= i < len(state["df"]): raise HTTPException(400,"Index must be in held-out replay period")
    return i
def iso(t): return t.isoformat()
def active(i):
    b=state.get("adapted")
    return b if b and b["cutoff"]<=i else state["baseline"]

@app.get("/api/status")
def status():
    return {"records":len(state["df"]),"test_start":state["test_start"],"last_index":len(state["df"])-1,
            "rating_kw":state["rated"],"first_timestamp":iso(state["df"].date_time.iloc[0]),"last_timestamp":iso(state["df"].date_time.iloc[-1]),
            "features":state["f"].shape[1],"humidity_available":"humidity" in state["df"],"lstm_available":state["baseline"]["lstm"] is not None,
            "mongo":state["db_message"],"gemini_configured":bool(os.getenv("GEMINI_API_KEY")),"mode":"Historical replay (GMT)"}

@app.get("/api/evaluation")
def eval_api(): return {"period":"Fixed chronological held-out test; baseline trained only on first 70%","metrics":state["evaluation"]}

def dashboard(i, hours=72, percentile=85, offset=0.):
    check_index(i)
    df,loads=state["df"],state["loads"]
    rated=float(np.quantile(loads[:state["train_end"]+1],percentile/100))
    ambient=df.temperature.to_numpy()[:i+1]+offset
    hist=thermal_history(loads[:i+1],ambient,rated)
    b=active(i)
    future=predict(b,i); prev=tuple(hist[-1,4:6]); cumulative=hist[-1,3]
    forecasts=[]
    for h,(load,prob,name,clf) in enumerate(future,1):
        prev,oil,hs,faa=thermal_step(load/rated,ambient[-1],prev)
        cumulative+=faa/LIFE_HOURS*100
        # classifier targets fixed training rating; scenario overload is separate load/rating rule
        forecasts.append({"horizon":h,"timestamp":iso(df.date_time.iloc[i]+pd.Timedelta(hours=h)),"load_kw":load,
                         "overload_probability":prob,"classifier":clf,"scenario_overload":bool(load>rated),
                         "model":name,"top_oil_c":oil,"hotspot_c":hs,"faa":faa,"cumulative_loss_pct":float(cumulative)})
    alerts=[]
    for x in forecasts:
        if x["overload_probability"]>=.5: alerts.append({"level":"warning","text":f'{x["horizon"]}h: classifier flags reference-rating overload ({x["overload_probability"]:.0%} score).'})
        if x["scenario_overload"]: alerts.append({"level":"warning","text":f'{x["horizon"]}h: forecast load exceeds selected scenario rating.'})
        if x["hotspot_c"]>=110: alerts.append({"level":"critical","text":f'{x["horizon"]}h: predicted hot-spot exceeds 110°C ageing reference.'})
    if hist[-1,1]>=110: alerts.insert(0,{"level":"critical","text":"Current simulated hot-spot exceeds ageing reference."})
    if loads[i]>rated: alerts.insert(0,{"level":"warning","text":"Observed load exceeds selected rating."})
    start=max(0,i-hours+1)
    history=[{"timestamp":iso(df.date_time.iloc[j]),"load_kw":float(loads[j]),"ambient_c":float(ambient[j]),
              "top_oil_c":float(hist[j,0]),"hotspot_c":float(hist[j,1]),"faa":float(hist[j,2]),"loss_pct":float(hist[j,3])} for j in range(start,i+1)]
    return {"index":i,"timestamp":iso(df.date_time.iloc[i]),"rating_kw":rated,"reference_rating_kw":state["rated"],
            "percentile":percentile,"ambient_offset_c":offset,"model_cutoff":iso(df.date_time.iloc[b["cutoff"]]),
            "adapted":b is state.get("adapted"),"current":{**history[-1],"loading_pct":float(loads[i]/rated*100),"period_feqa":float(hist[:,2].mean())},
            "forecasts":forecasts,"history":history,"alerts":alerts,"forecast_ambient":"Last observed ambient held constant plus scenario offset",
            "limitations":"Assumed rating, simulated thermal values, historical replay, classifier scores are not calibrated probabilities."}

@app.get("/api/dashboard")
def dash(index:int=Query(...),hours:int=Query(72,ge=24,le=336),percentile:int=Query(85,ge=60,le=95),offset:float=Query(0,ge=-10,le=25)):
    with lock: return dashboard(index,hours,percentile,offset)

class ReplayRequest(BaseModel):
    index:int
    percentile:int=Field(85,ge=60,le=95)
    offset:float=Field(0,ge=-10,le=25)

@app.post("/api/retrain")
def retrain(req:ReplayRequest):
    i=check_index(req.index)
    with lock:
        old=active(i)
        # Compare forecasts on observed rows preceding retraining; those forecasts must be from an older cutoff.
        y=state["loads"]
        ids=list(range(max(old["cutoff"],i-72),i))
        before=regression_metrics(y[np.array(ids)+1],[predict(old,j)[0][0] for j in ids]) if ids else None
        new=train_bundle(i)
        if state["baseline"]["lstm"] is not None: fit_lstm(new,epochs=12)
        state["adapted"]=new
        return {"message":"Retrained using observations through selected hour. Future performance not known yet.",
                "observed_pre_update_metrics":before,"trained_through":iso(state["df"].date_time.iloc[i]),
                "training_records":i+1,"note":"Updated model is in memory; fixed holdout metrics are not overwritten."}

@app.post("/api/snapshots")
def save_snapshot(req:ReplayRequest):
    db=state.get("mongo")
    if db is None: raise HTTPException(503,"MongoDB not connected")
    with lock: d=dashboard(req.index,24,req.percentile,req.offset)
    doc={k:d[k] for k in ["timestamp","index","rating_kw","reference_rating_kw","percentile","ambient_offset_c","current","forecasts","alerts","model_cutoff"]}
    doc["saved_at"]=datetime.now(timezone.utc).isoformat()
    try: result=db.snapshots.insert_one(doc)
    except Exception: raise HTTPException(503,"MongoDB write failed")
    return {"id":str(result.inserted_id),"message":"Snapshot saved"}

@app.get("/api/snapshots")
def snapshots():
    db=state.get("mongo")
    if db is None: return {"connected":False,"items":[]}
    try: return {"connected":True,"items":list(db.snapshots.find({},{"_id":0}).sort("saved_at",-1).limit(30))}
    except Exception: raise HTTPException(503,"MongoDB read failed")

class AssistantRequest(ReplayRequest):
    question:str=Field(min_length=1,max_length=1000)

@app.post("/api/assistant")
def assistant(req:AssistantRequest):
    key=os.getenv("GEMINI_API_KEY")
    if not key: raise HTTPException(503,"Set GEMINI_API_KEY in backend/.env; restart server")
    with lock: d=dashboard(req.index,24,req.percentile,req.offset)
    context={k:d[k] for k in ["timestamp","rating_kw","reference_rating_kw","current","forecasts","alerts","limitations","forecast_ambient"]}
    try:
        from google import genai
        client=genai.Client(api_key=key)
        prompt=("You explain an educational distribution-transformer historical simulation. Use only supplied data; distinguish simulated values, "
                "assumed rating and uncalibrated classifier scores. Do not invent measurements, safety guarantees or switching instructions. "
                "Explain in simple language and suggest human engineering review. Data: "+json.dumps(context)+"\nQuestion: "+req.question)
        response=client.models.generate_content(model=os.getenv("GEMINI_MODEL","gemini-2.5-flash"),contents=prompt)
        return {"answer":response.text or "No text returned by Gemini."}
    except Exception: raise HTTPException(502,"Gemini request failed; check key, model, quota, SDK and internet.")

@app.post("/api/upload-historical")
async def upload_historical(file: UploadFile = File(...), weather_file: UploadFile | None = File(None)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400,"Only CSV files are supported")
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as exc:
        raise HTTPException(400,f"Could not read CSV: {exc}")
    df.columns = [str(c).strip() for c in df.columns]
    rename = {"temperature_2m":"temperature","relative_humidity_2m":"humidity",
              "ambient_temperature":"temperature","ambient_c":"temperature","relative_humidity":"humidity"}
    df = df.rename(columns={c:rename[c] for c in df.columns if c in rename})
    required = {"date_time","load_kwh"}
    missing = required - set(df.columns)
    if missing:
        raise HTTPException(400,f"Missing required columns: {', '.join(sorted(missing))}")
    try:
        parsed = pd.to_datetime(df["date_time"], errors="coerce", utc=True)
        df["date_time"] = parsed.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    except Exception as exc:
        raise HTTPException(400,f"Invalid date_time values: {exc}")
    if "temperature" not in df.columns:
        weather_df = None
        if weather_file is not None:
            if not weather_file.filename.lower().endswith(".csv"):
                raise HTTPException(400,"Weather file must be a CSV")
            try:
                weather_df = pd.read_csv(io.BytesIO(await weather_file.read()))
            except Exception as exc:
                raise HTTPException(400,f"Could not read weather CSV: {exc}")
        if weather_df is None:
            try:
                weather_df = fetch_weather_for_load(df)
            except Exception as exc:
                raise HTTPException(502,f"Automatic Telangana weather fetch failed: {exc}")
        weather_df.columns = [str(c).strip() for c in weather_df.columns]
        weather_df = weather_df.rename(columns={c:rename[c] for c in weather_df.columns if c in rename})
        if not {"date_time","temperature","humidity"}.issubset(weather_df.columns):
            raise HTTPException(400,"Weather CSV must contain date_time, temperature and humidity")
        try:
            weather_df["date_time"] = pd.to_datetime(weather_df["date_time"], errors="coerce")
            if getattr(weather_df["date_time"].dt, "tz", None) is not None:
                weather_df["date_time"] = weather_df["date_time"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            df = df.merge(weather_df[["date_time","temperature","humidity"]], on="date_time", how="left", validate="one_to_one")
        except Exception as exc:
            raise HTTPException(400,f"Could not align uploaded weather data: {exc}")
    if "temperature" not in df.columns:
        raise HTTPException(400,"Temperature is missing after weather alignment")
    try:
        df = df.sort_values("date_time").reset_index(drop=True)
        numeric = ["load_kwh","temperature"] + (["humidity"] if "humidity" in df else [])
        df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    except Exception as exc:
        raise HTTPException(400,f"Invalid timestamp or numeric data: {exc}")
    if len(df) < LOOKBACK + 30:
        raise HTTPException(400,f"At least {LOOKBACK + 30} hourly records are required")
    if df[["date_time","load_kwh","temperature"] + (["humidity"] if "humidity" in df else [])].isna().any().any():
        raise HTTPException(400,"The CSV contains missing required values")
    if not (df.date_time.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise HTTPException(400,"Timestamps must be complete and hourly")

    with lock:
        original = {key: state.get(key) for key in ("df","f","loads","rated","train_end","test_start","baseline","adapted")}
        try:
            f = features(df)
            loads = f[:,0]
            train_end = max(LOOKBACK + 5, int(len(df) * .7) - 1)
            state.update(df=df,f=f,loads=loads,train_end=train_end,test_start=min(len(df)-1,train_end+1),
                         rated=float(np.quantile(loads[:train_end+1],.85)),adapted=None)
            bundle = train_bundle(train_end)
            i = len(df)-1
            future = predict(bundle,i)
            rated = float(state["rated"])
            ambient = df.temperature.to_numpy()
            hist = thermal_history(loads,ambient,rated)
            prev = tuple(hist[-1,4:6])
            forecasts=[]
            for h,(load,prob,name,clf) in enumerate(future,1):
                prev,oil,hs,faa = thermal_step(load/rated,float(ambient[-1]),prev)
                forecasts.append({"horizon":h,"timestamp":iso(df.date_time.iloc[i]+pd.Timedelta(hours=h)),
                                  "load_kw":load,"overload_probability":prob,"hotspot_c":hs,"top_oil_c":oil,
                                  "model":name,"classifier":clf})
            overheated = any(x["hotspot_c"] >= 110 for x in forecasts)
            return {"filename":file.filename,"records":len(df),"rating_kw":rated,
                    "timestamp":iso(df.date_time.iloc[i]),"current_hotspot_c":float(hist[-1,1]),
                    "forecasts":forecasts,"overheated":overheated,
                    "message":"Historical data validated and analyzed with the available forecasting models"}
        except Exception as exc:
            raise HTTPException(422,f"Upload analysis failed: {exc}")
        finally:
            for key,value in original.items():
                if value is None:
                    state.pop(key,None)
                else:
                    state[key]=value

class EmailRequest(BaseModel):
    recipient:str=Field(min_length=3,max_length=254)
    transformer:str=Field("Uploaded transformer",max_length=120)
    hotspot_c:float
    timestamp:str

@app.post("/api/send-overheat-email")
def send_overheat_email(req:EmailRequest):
    host=os.getenv("SMTP_HOST")
    port=int(os.getenv("SMTP_PORT","587"))
    username=os.getenv("SMTP_USERNAME")
    password=os.getenv("SMTP_PASSWORD")
    sender=os.getenv("SMTP_FROM",username or "")
    if not all((host,username,password,sender)):
        raise HTTPException(503,"SMTP is not configured. Set SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD and SMTP_FROM.")
    msg=EmailMessage()
    msg["Subject"]=f"Overheat alert: {req.transformer}"
    msg["From"]=sender
    msg["To"]=req.recipient
    msg.set_content(f"{req.transformer} is predicted to reach {req.hotspot_c:.1f} C at {req.timestamp}.\nPlease inspect the transformer and engineering safeguards.")
    try:
        with smtplib.SMTP(host,port,timeout=15) as smtp:
            smtp.starttls()
            smtp.login(username,password)
            smtp.send_message(msg)
    except Exception as exc:
        raise HTTPException(502,f"Email could not be sent: {exc}")
    return {"message":"Overheat alert email sent"}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--train-lstm",action="store_true")
    args=parser.parse_args()
    if args.train_lstm:
        import hashlib
        df=load_data(); f=features(df); n=len(df); cutoff=int(n*.7)-1
        state.update(df=df,f=f,loads=f[:,0],train_end=cutoff,test_start=int(n*.85),rated=float(np.quantile(f[:cutoff+1,0],.85)))
        b={"cutoff":cutoff}
        fit_lstm(b)
        b["lstm"].save(MODELS/"lstm.keras")
        joblib.dump({"scaler":b["scaler"],"signature":hashlib.sha256(f[:cutoff+1].tobytes()).hexdigest()},MODELS/"lstm_scaler.joblib")
        print("LSTM saved. Start server with uvicorn main:app --port 8000")
    else:
        import uvicorn
        uvicorn.run(app,host="127.0.0.1",port=8000)
