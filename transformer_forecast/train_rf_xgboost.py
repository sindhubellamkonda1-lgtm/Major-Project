import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

# ---------------- Settings ----------------
OVERLOAD_PERCENTILE = 85   # threshold = this percentile of TRAINING load (assumed rating)
LOOKBACK = 24              # past 24 hours as input
HORIZONS = [1, 2, 3]       # predict overload 1h, 2h, 3h ahead
SEED = 42
FORECAST_CSV = 'lstm_actual_vs_predicted_full.csv'   # optional, from trainn_lstm.py

# ---------------- 1. Load & preprocess (same as forecasting scripts) ----------------
df = pd.read_csv('transformer_combined_load_profile_hourly.csv', parse_dates=['date_time'])
df = df.sort_values('date_time').reset_index(drop=True)

dt = df['date_time'].dt
df['hour'] = dt.hour
df['day_of_week'] = dt.dayofweek
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['month'] = dt.month
df['season'] = df['month'].apply(lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3)
df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
df['dow_sin'] = np.sin(2*np.pi*df['day_of_week']/7)
df['dow_cos'] = np.cos(2*np.pi*df['day_of_week']/7)

weather_df = pd.read_csv('london_weather_hourly.csv', parse_dates=['date_time'])
if weather_df['date_time'].dt.tz is not None:
    weather_df['date_time'] = weather_df['date_time'].dt.tz_localize(None)
if df['date_time'].dt.tz is not None:
    df['date_time'] = df['date_time'].dt.tz_localize(None)
df = df.merge(weather_df, on='date_time', how='left')
df[['temperature', 'humidity']] = df[['temperature', 'humidity']].ffill().bfill()

# ---------------- 2. Chronological split ----------------
n = len(df)
train_df = df.iloc[:int(n*0.70)].reset_index(drop=True)
val_df   = df.iloc[int(n*0.70):int(n*0.85)].reset_index(drop=True)
test_df  = df.iloc[int(n*0.85):].reset_index(drop=True)

# Overload threshold from TRAINING data only (no leakage)
THRESHOLD = train_df['load_kwh'].quantile(OVERLOAD_PERCENTILE / 100)
print(f"Overload threshold ({OVERLOAD_PERCENTILE}th pct of train load): {THRESHOLD:.1f} kWh")

# Trees do not need normalization, so raw values are used
FEATURES = ['load_kwh', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
            'is_weekend', 'season', 'temperature', 'humidity']

# ---------------- 3. Build windows + overload labels ----------------
def make_dataset(split_df):
    data = split_df[FEATURES].values
    load = split_df['load_kwh'].values
    over = (load > THRESHOLD).astype(int)
    max_h = max(HORIZONS)
    X, cur, Y = [], [], {h: [] for h in HORIZONS}
    for t in range(LOOKBACK - 1, len(split_df) - max_h):
        X.append(data[t - LOOKBACK + 1: t + 1].ravel())
        cur.append(load[t])
        for h in HORIZONS:
            Y[h].append(over[t + h])
    return np.array(X), np.array(cur), {h: np.array(v) for h, v in Y.items()}

X_train, cur_train, Y_train = make_dataset(train_df)
X_val,   cur_val,   Y_val   = make_dataset(val_df)
X_test,  cur_test,  Y_test  = make_dataset(test_df)

print(f"\nSamples -> train: {len(X_train)} | val: {len(X_val)} | test: {len(X_test)}")
for h in HORIZONS:
    print(f"h={h}: overload hours  train {Y_train[h].sum()} ({Y_train[h].mean()*100:.1f}%) | "
          f"val {Y_val[h].sum()} | test {Y_test[h].sum()} ({Y_test[h].mean()*100:.1f}%)")
if Y_test[1].sum() < 20:
    print("WARNING: very few overload hours in the test set - metrics will be noisy.")

# ---------------- 4. Metrics ----------------
def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall) else 0.0
    accuracy  = (tp + tn) / (tp + tn + fp + fn)
    far       = fp / (fp + tn) if (fp + tn) else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1,
            'accuracy': accuracy, 'far': far,
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}

# ---------------- 5. Train RF and XGBoost for each horizon ----------------
results = {}
cms = {}   # for confusion-matrix plot

for h in HORIZONS:
    y_tr, y_te = Y_train[h], Y_test[h]

    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_tr)
    p_rf = rf.predict(X_test)
    results[f'Random Forest|{h}'] = compute_metrics(y_te, p_rf)

    pos = max(int(y_tr.sum()), 1)
    spw = (len(y_tr) - y_tr.sum()) / pos
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                        scale_pos_weight=spw, random_state=SEED,
                        eval_metric='logloss', n_jobs=-1)
    xgb.fit(X_train, y_tr)
    p_xgb = xgb.predict(X_test)
    results[f'XGBoost|{h}'] = compute_metrics(y_te, p_xgb)

    # Baseline 1: persistence rule - alarm if the CURRENT load is already above threshold
    results[f'Persistence rule|{h}'] = compute_metrics(y_te, (cur_test > THRESHOLD).astype(int))

# Baseline 2 (1h only): threshold the LSTM forecast, if its predictions file exists
if os.path.exists(FORECAST_CSV):
    fc = pd.read_csv(FORECAST_CSV)
    m = min(len(fc), len(Y_test[1]))
    rule = (fc['predicted_kwh'].values[:m] > THRESHOLD).astype(int)
    results['LSTM forecast rule|1'] = compute_metrics(Y_test[1][:m], rule)
else:
    print(f"Note: {FORECAST_CSV} not found - skipping the LSTM-forecast rule baseline.")

# ---------------- 6. Print + save ----------------
print("\n=== Overload classification - test set ===")
print(f"{'Model':<24}{'h':>2}  {'Prec':>6}{'Recall':>8}{'F1':>7}{'Acc':>7}{'FAR':>7}")
for key, r in results.items():
    name, h = key.split('|')
    print(f"{name:<24}{h:>2}  {r['precision']:>6.3f}{r['recall']:>8.3f}{r['f1']:>7.3f}"
          f"{r['accuracy']:>7.3f}{r['far']:>7.3f}")

with open('overload_classification_metrics.json', 'w') as f:
    json.dump({'threshold_kwh': float(THRESHOLD),
               'percentile': OVERLOAD_PERCENTILE,
               'results': results}, f, indent=2)

# ---------------- 7. Results table image ----------------
rows = [['Model', 'Horizon', 'Precision', 'Recall', 'F1', 'Accuracy', 'FAR']]
for key, r in results.items():
    name, h = key.split('|')
    rows.append([name, f'{h}h', f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                 f"{r['f1']:.3f}", f"{r['accuracy']:.3f}", f"{r['far']:.3f}"])

fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.2))
ax.axis('off')
tbl = ax.table(cellText=rows, cellLoc='center', loc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 1.5)
for c in range(len(rows[0])):
    tbl[0, c].set_facecolor('#2563eb')
    tbl[0, c].set_text_props(color='white', weight='bold')
plt.title(f'Overload Classification - Test Set (threshold = {THRESHOLD:.0f} kWh)', fontsize=12, pad=12)
plt.tight_layout()
plt.savefig('overload_classification_table.png', dpi=200, bbox_inches='tight')
plt.close()

# ---------------- 8. Confusion matrices (RF and XGBoost x 3 horizons) ----------------
fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
for i, model_name in enumerate(['Random Forest', 'XGBoost']):
    for j, h in enumerate(HORIZONS):
        r = results[f'{model_name}|{h}']
        cm = np.array([[r['tn'], r['fp']], [r['fn'], r['tp']]])
        ax = axes[i, j]
        ax.imshow(cm, cmap='Blues')
        for (a, b), v in np.ndenumerate(cm):
            ax.text(b, a, str(v), ha='center', va='center',
                    color='white' if v > cm.max()/2 else 'black', fontsize=13)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Normal', 'Overload']); ax.set_yticklabels(['Normal', 'Overload'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        ax.set_title(f'{model_name} - {h}h ahead')
plt.tight_layout()
plt.savefig('overload_confusion_matrices.png', dpi=200)
plt.close()

print("\nDone! Saved: overload_classification_metrics.json, overload_classification_table.png, "
      "overload_confusion_matrices.png")