import pandas as pd
import numpy as np
import json
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from metrics import evaluate_all

tf.random.set_seed(42)
np.random.seed(42)

# False = simple CNN-LSTM, True = inception-style CNN-LSTM (Wang & Zhao 2021)
USE_INCEPTION = True
MODEL_NAME = "CNN-LSTM (Inception)" if USE_INCEPTION else "CNN-LSTM"
TAG = "cnn_lstm_inception" if USE_INCEPTION else "cnn_lstm"

# ---------- 1. Load & preprocess (identical to trainn_lstm.py) ----------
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

# Merge weather
weather_df = pd.read_csv('london_weather_hourly.csv', parse_dates=['date_time'])
if weather_df['date_time'].dt.tz is not None:
    weather_df['date_time'] = weather_df['date_time'].dt.tz_localize(None)
if df['date_time'].dt.tz is not None:
    df['date_time'] = df['date_time'].dt.tz_localize(None)

df = df.merge(weather_df, on='date_time', how='left')
n_missing = df[['temperature', 'humidity']].isna().sum().sum()
if n_missing:
    print(f"Warning: {n_missing} missing weather values after merge - forward-filling.")
    df[['temperature', 'humidity']] = df[['temperature', 'humidity']].ffill().bfill()

df['temperature_norm'] = (df['temperature'] - df['temperature'].min()) / (df['temperature'].max() - df['temperature'].min())
df['humidity_norm'] = (df['humidity'] - df['humidity'].min()) / (df['humidity'].max() - df['humidity'].min())

load_min, load_max = df['load_kwh'].min(), df['load_kwh'].max()
df['load_norm'] = (df['load_kwh'] - load_min) / (load_max - load_min)

# ---------- 2. Chronological split (same 70/15/15) ----------
n = len(df)
train_df = df.iloc[:int(n*0.70)].reset_index(drop=True)
val_df   = df.iloc[int(n*0.70):int(n*0.85)].reset_index(drop=True)
test_df  = df.iloc[int(n*0.85):].reset_index(drop=True)
print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# ---------- 3. Build sequences ----------
FEATURES = ['load_norm', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
            'is_weekend', 'season', 'temperature_norm', 'humidity_norm']
LOOKBACK = 24   # past 24 hours
HORIZON = 1     # forecast next hour

def make_sequences(data_df, lookback, horizon):
    data = data_df[FEATURES].values
    target = data_df['load_norm'].values
    X, y = [], []
    for i in range(len(data_df) - lookback - horizon + 1):
        X.append(data[i:i+lookback])
        y.append(target[i+lookback+horizon-1])
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(train_df, LOOKBACK, HORIZON)
X_val, y_val     = make_sequences(val_df, LOOKBACK, HORIZON)
X_test, y_test   = make_sequences(test_df, LOOKBACK, HORIZON)
print("X_train:", X_train.shape, "X_val:", X_val.shape, "X_test:", X_test.shape)

# ---------- 4. Build CNN-LSTM ----------
def build_cnn_lstm(lookback, n_features, inception=False):
    inp = layers.Input(shape=(lookback, n_features))

    if not inception:
        # Simple CNN front-end: two stacked Conv1D layers
        x = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu')(inp)
        x = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu')(x)
    else:
        # Inception-style: parallel branches with different receptive fields
        b1 = layers.Conv1D(32, 1, padding='same', activation='relu')(inp)
        b2 = layers.Conv1D(32, 1, padding='same', activation='relu')(inp)
        b2 = layers.Conv1D(32, 3, padding='same', activation='relu')(b2)
        b3 = layers.Conv1D(32, 3, padding='same', activation='relu')(inp)
        b3 = layers.Conv1D(32, 3, padding='same', activation='relu')(b3)
        x = layers.concatenate([b1, b2, b3], axis=-1)

    x = layers.LSTM(50, activation='relu')(x)
    out = layers.Dense(1)(x)
    return keras.Model(inp, out)

model = build_cnn_lstm(LOOKBACK, len(FEATURES), inception=USE_INCEPTION)
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=50, batch_size=32, verbose=1)

# ---------- 5. Predict & de-normalize ----------
y_pred_norm = model.predict(X_test).flatten()

def denorm(x):
    return x * (load_max - load_min) + load_min

y_test_actual = denorm(y_test)
y_pred_actual = denorm(y_pred_norm)

# ---------- 6. Evaluate & save ----------
results = evaluate_all(y_test_actual, y_pred_actual, model_name=MODEL_NAME)
results = {k: float(v) for k, v in results.items()}

with open(f'{TAG}_metrics.json', 'w') as f:
    json.dump(results, f, indent=2)
model.save(f'{TAG}.keras')

# ---------- 7. Actual vs predicted graph ----------
plt.figure(figsize=(12, 5))
plt.plot(y_test_actual[:72], label='Actual load', color='#2563eb')
plt.plot(y_pred_actual[:72], label=f'{MODEL_NAME} predicted', color='#16a34a')
plt.title(f'{MODEL_NAME}: Actual vs Predicted Transformer Load (first 72 test hours)')
plt.xlabel('Hour (test set)')
plt.ylabel('Load (kWh)')
plt.legend()
plt.tight_layout()
plt.savefig(f'{TAG}_actual_vs_predicted.png', dpi=200)
plt.close()

# ---------- 8. Full predictions CSV ----------
pd.DataFrame({
    'hour': np.arange(1, len(y_test_actual) + 1),
    'actual_kwh': y_test_actual,
    'predicted_kwh': y_pred_actual,
    'error_kwh': y_test_actual - y_pred_actual
}).to_csv(f'{TAG}_actual_vs_predicted_full.csv', index=False)

# ---------- 9. Comparison table (reads whichever result files exist) ----------
candidates = [
    ('LSTM (+ weather)',     'lstm_metrics.json'),
    ('CNN-LSTM',             'cnn_lstm_metrics.json'),
    ('CNN-LSTM (Inception)', 'cnn_lstm_inception_metrics.json'),
]

table_rows = [['Model', 'RMSE (kWh)', 'MAE (kWh)', 'MAPE (%)']]
for name, path in candidates:
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f)
        table_rows.append([name, f"{m['rmse']:.2f}", f"{m['mae']:.2f}", f"{m['mape']:.2f}"])
    else:
        print(f"Note: {path} not found - skipping '{name}' in the comparison table.")

fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(table_rows) + 1))
ax.axis('off')
tbl = ax.table(cellText=table_rows, cellLoc='center', loc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 1.6)
for col in range(4):
    tbl[0, col].set_facecolor('#2563eb')
    tbl[0, col].set_text_props(color='white', weight='bold')
plt.title('Model Comparison - Test Set', fontsize=12, pad=15)
plt.tight_layout()
plt.savefig('model_comparison_table.png', dpi=200, bbox_inches='tight')
plt.close()

print(f"\nDone! Saved: {TAG}.keras, {TAG}_metrics.json, {TAG}_actual_vs_predicted.png, "
      f"{TAG}_actual_vs_predicted_full.csv, model_comparison_table.png")