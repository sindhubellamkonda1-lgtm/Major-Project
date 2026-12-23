import pandas as pd
import numpy as np
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from metrics import evaluate_all

tf.random.set_seed(42)
np.random.seed(42)

# 1. Load & preprocess 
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

#1b. Merge weather data 
weather_df = pd.read_csv('london_weather_hourly.csv', parse_dates=['date_time'])

# Making sure both date_time columns are timezone-naive before merging
if weather_df['date_time'].dt.tz is not None:
    weather_df['date_time'] = weather_df['date_time'].dt.tz_localize(None)
if df['date_time'].dt.tz is not None:
    df['date_time'] = df['date_time'].dt.tz_localize(None)

df = df.merge(weather_df, on='date_time', how='left')

n_missing_weather = df[['temperature', 'humidity']].isna().sum().sum()
if n_missing_weather:
    print(f"Warning: {n_missing_weather} rows missing weather after merge — forward-filling.")
    df[['temperature', 'humidity']] = df[['temperature', 'humidity']].ffill().bfill()

# Normalizing weather features the same way as load
temp_min, temp_max = df['temperature'].min(), df['temperature'].max()
hum_min, hum_max = df['humidity'].min(), df['humidity'].max()
df['temperature_norm'] = (df['temperature'] - temp_min) / (temp_max - temp_min)
df['humidity_norm'] = (df['humidity'] - hum_min) / (hum_max - hum_min)

load_min, load_max = df['load_kwh'].min(), df['load_kwh'].max()
df['load_norm'] = (df['load_kwh'] - load_min) / (load_max - load_min)

# 2. Chronological split of data
n = len(df)
train_df = df.iloc[:int(n*0.70)].reset_index(drop=True)
val_df   = df.iloc[int(n*0.70):int(n*0.85)].reset_index(drop=True)
test_df  = df.iloc[int(n*0.85):].reset_index(drop=True)

print(f"Train: {len(train_df)} rows | Val: {len(val_df)} rows | Test: {len(test_df)} rows")

# 3. Build sequences 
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

# 4. Build & train LSTM
model = keras.Sequential([
    layers.Input(shape=(LOOKBACK, len(FEATURES))),
    layers.LSTM(50, activation='relu'),
    layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=50, batch_size=32, verbose=1)

# 5. Predict & de-normalize 
y_pred_norm = model.predict(X_test).flatten()

def denorm(x):
    return x * (load_max - load_min) + load_min

y_test_actual = denorm(y_test)
y_pred_actual = denorm(y_pred_norm)

# 6. Evaluate with the three metrics 
results = evaluate_all(y_test_actual, y_pred_actual, model_name="LSTM Baseline (+ Weather)")

# Saving metrics to JSON for later comparison with CNN-LSTM / RF
with open('lstm_metrics.json', 'w') as f:
    json.dump(results, f, indent=2)

model.save('lstm_baseline.keras')

# 7. Plot 1: Actual vs Predicted graph 
plt.figure(figsize=(12, 5))
plt.plot(y_test_actual[:72], label='Actual load', color='#2563eb')
plt.plot(y_pred_actual[:72], label='LSTM predicted', color='#f97316')
plt.title('LSTM Baseline (+Weather): Actual vs Predicted Transformer Load (first 72 test hours)')
plt.xlabel('Hour (test set)')
plt.ylabel('Load (kWh)')
plt.legend()
plt.tight_layout()
plt.savefig('lstm_actual_vs_predicted.png', dpi=200)
plt.close()

# 8. Table: Actual vs Predicted load values 
N_ROWS = 24  # how many test hours to show in the table

table_rows = [['Hour', 'Actual (kWh)', 'Predicted (kWh)', 'Error (kWh)']]
for i in range(N_ROWS):
    actual = y_test_actual[i]
    predicted = y_pred_actual[i]
    error = actual - predicted
    table_rows.append([str(i + 1), f"{actual:.2f}", f"{predicted:.2f}", f"{error:+.2f}"])

fig, ax = plt.subplots(figsize=(7, 0.4 * N_ROWS + 1))
ax.axis('off')

table = ax.table(cellText=table_rows, cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.3)

for col in range(4):
    cell = table[0, col]
    cell.set_facecolor('#2563eb')
    cell.set_text_props(color='white', weight='bold')

plt.title('LSTM Baseline (+Weather) — Actual vs Predicted Load (first 24 test hours)', fontsize=12, pad=20)
plt.tight_layout()
plt.savefig('lstm_actual_vs_predicted_table.png', dpi=200, bbox_inches='tight')
plt.close()


comparison_df = pd.DataFrame({
    'hour': np.arange(1, len(y_test_actual) + 1),
    'actual_kwh': y_test_actual,
    'predicted_kwh': y_pred_actual,
    'error_kwh': y_test_actual - y_pred_actual
})
comparison_df.to_csv('lstm_actual_vs_predicted_full.csv', index=False)

print("\nDone! Files saved: lstm_baseline.keras, lstm_metrics.json, lstm_actual_vs_predicted.png, "
      "lstm_actual_vs_predicted_table.png, lstm_actual_vs_predicted_full.csv")