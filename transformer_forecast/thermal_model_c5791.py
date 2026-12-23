"""
IEEE C57.91 thermal model (top-oil, hot-spot, aging, loss of life) in Python.

Purpose: reference implementation to cross-check the Simulink/Simscape model later.
Inputs : transformer_combined_load_profile_hourly.csv, london_weather_hourly.csv
         (optional) lstm_actual_vs_predicted_full.csv  -> forecast-driven thermal run
Note   : equations are the STANDARD IEEE C57.91 forms:
           dTheta_TO,U = dTheta_TO,R * [(K^2 * R + 1) / (R + 1)]^n
           dTheta_TO   = (dTheta_TO,U - dTheta_TO,i) * (1 - exp(-dt/tau_TO)) + dTheta_TO,i
           dTheta_H,U  = dTheta_H,R * K^(2m)
           dTheta_H    = (dTheta_H,U - dTheta_H,i) * (1 - exp(-dt/tau_W)) + dTheta_H,i
           Theta_H     = Theta_A + dTheta_TO + dTheta_H
           F_AA        = exp(15000/383 - 15000/(Theta_H + 273))
         (Muthukaruppan et al. print (K^2+1)/(R+1) and exp(+24/tau); both look like typos:
          at K = 1 the first must return the rated rise, and the exponential must decay.)
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------- Settings -------------------------------
LOAD_CSV = 'transformer_combined_load_profile_hourly.csv'
WEATHER_CSV = 'london_weather_hourly.csv'
FORECAST_CSV = 'lstm_actual_vs_predicted_full.csv'   # optional (from trainn_lstm.py)

RATED_PERCENTILE = 85     # rated load = this percentile of TRAINING load (same as classifier)
PARAM_SET = 'typical'     # 'typical' or 'paper' (used for the main plots / forecast run)
DT_MIN = 60.0             # time step in minutes (hourly data)
NORMAL_LIFE_H = 180000.0  # normal insulation life in hours (IEEE C57.91 benchmark value)
LOOKBACK = 24             # must match the forecasting scripts (aligns forecast with data)

# Time constants are in MINUTES. Replace with datasheet values of your real transformer.
PARAMS = {
    # Table I of Muthukaruppan et al. (15 kVA transformer)
    'paper':   dict(R=5.0, dTO_R=35.0, dH_R=15.0, tau_TO=200.0, tau_W=7.0, n=0.8, m=0.8),
    # Textbook 65 C-rise design: 30 C ambient + 55 + 25 = 110 C hot-spot at rated load
    'typical': dict(R=5.0, dTO_R=55.0, dH_R=25.0, tau_TO=180.0, tau_W=7.0, n=0.8, m=0.8),
}


# ------------------------------- Thermal model -------------------------------
def thermal_model(K, ambient, p, dt_min=DT_MIN):
    """K: per-unit load (load / rated), ambient: deg C. Returns dict of arrays."""
    K = np.asarray(K, dtype=float)
    ambient = np.asarray(ambient, dtype=float)
    a_to = 1.0 - np.exp(-dt_min / p['tau_TO'])
    a_w = 1.0 - np.exp(-dt_min / p['tau_W'])

    dTO_u = p['dTO_R'] * ((K ** 2 * p['R'] + 1.0) / (p['R'] + 1.0)) ** p['n']
    dH_u = p['dH_R'] * K ** (2.0 * p['m'])

    dTO = np.zeros_like(K)
    dH = np.zeros_like(K)
    prev_to, prev_h = dTO_u[0], dH_u[0]          # start at steady state of the first hour
    for t in range(len(K)):
        dTO[t] = (dTO_u[t] - prev_to) * a_to + prev_to
        dH[t] = (dH_u[t] - prev_h) * a_w + prev_h
        prev_to, prev_h = dTO[t], dH[t]

    top_oil = ambient + dTO
    hot_spot = ambient + dTO + dH
    faa = np.exp(15000.0 / 383.0 - 15000.0 / (hot_spot + 273.0))
    dt_h = dt_min / 60.0
    lol_pct = faa.sum() * dt_h / NORMAL_LIFE_H * 100.0
    return dict(top_oil=top_oil, hot_spot=hot_spot, faa=faa,
                feqa=float(faa.mean()), lol_pct=float(lol_pct))


def summarize(res):
    hs = res['hot_spot']
    return dict(peak_hot_spot=float(hs.max()),
                hours_above_110=int((hs > 110).sum()),
                hours_above_200=int((hs > 200).sum()),
                peak_faa=float(res['faa'].max()),
                feqa=res['feqa'], lol_pct=res['lol_pct'])


# ------------------------------- Sanity check -------------------------------
print("=== Sanity check: rated load (K = 1) at 30 C ambient ===")
for name, p in PARAMS.items():
    r = thermal_model(np.ones(500), np.full(500, 30.0), p)
    print(f"  {name:8s}: hot-spot = {r['hot_spot'][-1]:.1f} C, F_AA = {r['faa'][-1]:.2f}")
print("  (typical set should give 110.0 C and F_AA = 1.00 - the IEEE normal-life reference)\n")

# ------------------------------- Load data -------------------------------
df = pd.read_csv(LOAD_CSV, parse_dates=['date_time']).sort_values('date_time').reset_index(drop=True)
weather = pd.read_csv(WEATHER_CSV, parse_dates=['date_time'])
if weather['date_time'].dt.tz is not None:
    weather['date_time'] = weather['date_time'].dt.tz_localize(None)
if df['date_time'].dt.tz is not None:
    df['date_time'] = df['date_time'].dt.tz_localize(None)
df = df.merge(weather[['date_time', 'temperature']], on='date_time', how='left')
df['temperature'] = df['temperature'].ffill().bfill()

n = len(df)
train_load = df['load_kwh'].iloc[:int(n * 0.70)]
RATED = float(train_load.quantile(RATED_PERCENTILE / 100.0))
df['K'] = df['load_kwh'] / RATED
print(f"Rated load (assumed) = {RATED:.1f} kWh/h  ({RATED_PERCENTILE}th pct of training load)")
print(f"Peak K = {df['K'].max():.3f} pu | Ambient range {df['temperature'].min():.1f} to "
      f"{df['temperature'].max():.1f} C\n")

# ------------------------------- Main run (actual load) -------------------------------
res = thermal_model(df['K'].values, df['temperature'].values, PARAMS[PARAM_SET])
df['top_oil'], df['hot_spot'], df['faa'] = res['top_oil'], res['hot_spot'], res['faa']
df.to_csv('thermal_results_hourly.csv', index=False)

# Summary for both parameter sets at the chosen rating
summary = {}
for name, p in PARAMS.items():
    summary[name] = summarize(thermal_model(df['K'].values, df['temperature'].values, p))

# Sensitivity of loss of life to the assumed rating (parameter set = PARAM_SET)
sens_rows = []
for pct in [60, 70, 75, 80, 85, 90, 95]:
    rated_p = float(train_load.quantile(pct / 100.0))
    Kp = df['load_kwh'].values / rated_p
    r = thermal_model(Kp, df['temperature'].values, PARAMS[PARAM_SET])
    s = summarize(r)
    sens_rows.append(dict(percentile=pct, rated_kwh=rated_p, peak_K=float(Kp.max()), **s))

# ------------------------------- Forecast-driven run (AI -> thermal) -------------------------------
forecast_result = None
if os.path.exists(FORECAST_CSV):
    fc = pd.read_csv(FORECAST_CSV)
    start = int(n * 0.85) + LOOKBACK            # first test target row in the dataset
    seg = df.iloc[start:start + len(fc)].reset_index(drop=True)
    m = min(len(seg), len(fc))
    seg, fc = seg.iloc[:m], fc.iloc[:m]
    ambient = seg['temperature'].values
    r_act = thermal_model(fc['actual_kwh'].values / RATED, ambient, PARAMS[PARAM_SET])
    r_fc = thermal_model(fc['predicted_kwh'].values / RATED, ambient, PARAMS[PARAM_SET])
    err = r_fc['hot_spot'] - r_act['hot_spot']
    forecast_result = dict(
        hours=int(m),
        peak_hot_spot_actual=float(r_act['hot_spot'].max()),
        peak_hot_spot_forecast=float(r_fc['hot_spot'].max()),
        hot_spot_mae_c=float(np.abs(err).mean()),
        hot_spot_max_abs_err_c=float(np.abs(err).max()),
        lol_pct_actual=r_act['lol_pct'],
        lol_pct_forecast=r_fc['lol_pct'],
        feqa_actual=r_act['feqa'],
        feqa_forecast=r_fc['feqa'])
else:
    print(f"Note: {FORECAST_CSV} not found - skipping forecast-driven thermal run.")

# ------------------------------- Print results -------------------------------
print("=== Thermal results at the chosen rating (actual load, full period) ===")
for name, s in summary.items():
    print(f"{name:8s}: peak hot-spot {s['peak_hot_spot']:.1f} C | hours >110C: {s['hours_above_110']} | "
          f">200C: {s['hours_above_200']} | F_EQA {s['feqa']:.4f} | LOL {s['lol_pct']:.5f} %")
print(f"\n=== Sensitivity to assumed rating ({PARAM_SET} parameters) ===")
print(f"{'pct':>4}{'rated':>9}{'peakK':>8}{'peak HS':>9}{'h>110':>7}{'F_EQA':>9}{'LOL %':>11}")
for r in sens_rows:
    print(f"{r['percentile']:>4}{r['rated_kwh']:>9.0f}{r['peak_K']:>8.2f}{r['peak_hot_spot']:>9.1f}"
          f"{r['hours_above_110']:>7}{r['feqa']:>9.3f}{r['lol_pct']:>11.5f}")
if forecast_result:
    print("\n=== Forecast-driven vs actual-driven thermal run (test period) ===")
    for k, v in forecast_result.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

with open('thermal_metrics.json', 'w') as f:
    json.dump(dict(rated_kwh=RATED, rated_percentile=RATED_PERCENTILE, param_set=PARAM_SET,
                   params=PARAMS, summary=summary, sensitivity=sens_rows,
                   forecast_vs_actual=forecast_result), f, indent=2)

# ------------------------------- Plots -------------------------------
# 1) Hot-spot / top-oil over the whole period with IEEE limits
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
ax[0].plot(df['date_time'], df['hot_spot'], color='#dc2626', lw=1, label='Hot-spot temperature')
ax[0].plot(df['date_time'], df['top_oil'], color='#2563eb', lw=1, label='Top-oil temperature')
ax[0].plot(df['date_time'], df['temperature'], color='#6b7280', lw=0.8, label='Ambient')
ax[0].axhline(110, color='orange', ls='--', label='110 C normal-life limit')
ax[0].axhline(200, color='black', ls='--', label='200 C hot-spot limit')
ax[0].set_ylabel('Temperature (C)')
ax[0].set_title(f'IEEE C57.91 thermal response ({PARAM_SET} parameters, rated = {RATED:.0f} kWh/h)')
ax[0].legend(loc='upper right', fontsize=8)
ax[1].plot(df['date_time'], df['K'], color='#16a34a', lw=1)
ax[1].axhline(1.0, color='k', ls=':')
ax[1].set_ylabel('Load (pu)')
ax[1].set_xlabel('Date')
plt.tight_layout()
plt.savefig('thermal_hotspot_plot.png', dpi=200)
plt.close()

# 2) Summary + sensitivity tables
rows1 = [['Parameter set', 'Peak hot-spot (C)', 'Hours >110 C', 'Hours >200 C', 'F_EQA', 'Loss of life (%)']]
for name, s in summary.items():
    rows1.append([name, f"{s['peak_hot_spot']:.1f}", s['hours_above_110'], s['hours_above_200'],
                  f"{s['feqa']:.4f}", f"{s['lol_pct']:.5f}"])
rows2 = [['Rated pct', 'Rated (kWh/h)', 'Peak K (pu)', 'Peak hot-spot (C)',
          'Hours >110 C', 'F_EQA', 'Loss of life (%)']]
for r in sens_rows:
    rows2.append([f"{r['percentile']}th", f"{r['rated_kwh']:.0f}", f"{r['peak_K']:.2f}",
                  f"{r['peak_hot_spot']:.1f}", r['hours_above_110'], f"{r['feqa']:.3f}", f"{r['lol_pct']:.5f}"])

fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), gridspec_kw={'height_ratios': [1, 3]})
for ax_, rows, title in [(axes[0], rows1, f'Thermal results at rated = {RATED_PERCENTILE}th percentile'),
                         (axes[1], rows2, f'Sensitivity to assumed rating ({PARAM_SET} parameters)')]:
    ax_.axis('off')
    tb = ax_.table(cellText=rows, cellLoc='center', loc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.5)
    for c in range(len(rows[0])):
        tb[0, c].set_facecolor('#2563eb')
        tb[0, c].set_text_props(color='white', weight='bold')
    ax_.set_title(title, fontsize=11)
plt.tight_layout()
plt.savefig('thermal_summary_table.png', dpi=200, bbox_inches='tight')
plt.close()

# 3) Forecast-driven vs actual-driven hot-spot
if forecast_result:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(r_act['hot_spot'], color='#2563eb', label='Hot-spot from ACTUAL load')
    ax.plot(r_fc['hot_spot'], color='#f97316', label='Hot-spot from FORECAST load')
    ax.axhline(110, color='orange', ls='--', alpha=0.6, label='110 C limit')
    ax.set_xlabel('Hour (test set)')
    ax.set_ylabel('Hot-spot temperature (C)')
    ax.set_title('AI forecast -> thermal model: hot-spot from actual vs forecast load')
    ax.legend()
    plt.tight_layout()
    plt.savefig('thermal_forecast_vs_actual.png', dpi=200)
    plt.close()

print("\nDone! Saved: thermal_results_hourly.csv, thermal_metrics.json, thermal_hotspot_plot.png, "
      "thermal_summary_table.png" + (", thermal_forecast_vs_actual.png" if forecast_result else ""))