
import argparse
import pandas as pd
import requests

LOAD_CSV = 'transformer_combined_load_profile_hourly.csv'
OUTPUT_CSV = 'telangana_weather_hourly.csv'

# Default approximate Telangana location. Override for the exact Godishala coordinates.
LATITUDE = 18.187629
LONGITUDE = 79.346433
TIMEZONE = "Asia/Kolkata"


def get_date_range(csv_path):
    df = pd.read_csv(csv_path, parse_dates=['date_time'])
    start = df['date_time'].min().strftime('%Y-%m-%d')
    end = df['date_time'].max().strftime('%Y-%m-%d')
    return start, end


def fetch_weather(start_date, end_date, latitude=LATITUDE, longitude=LONGITUDE):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": TIMEZONE,
    }
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()

    weather_df = pd.DataFrame({
        "date_time": pd.to_datetime(data["hourly"]["time"]),
        "temperature": data["hourly"]["temperature_2m"],
        "humidity": data["hourly"]["relative_humidity_2m"],
    })
    return weather_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("load_csv", nargs="?", default=LOAD_CSV)
    parser.add_argument("--output", default=OUTPUT_CSV)
    parser.add_argument("--latitude", type=float, default=LATITUDE)
    parser.add_argument("--longitude", type=float, default=LONGITUDE)
    args = parser.parse_args()
    start, end = get_date_range(args.load_csv)
    print(f"Load data spans {start} to {end}")
    print(f"Fetching matching Telangana weather from Open-Meteo ({args.latitude}, {args.longitude})...")

    weather_df = fetch_weather(start, end, args.latitude, args.longitude)

    # Sanity check for missing hours / NaNs from the API
    n_missing = weather_df[['temperature', 'humidity']].isna().sum().sum()
    if n_missing:
        print(f"Warning: {n_missing} missing weather values — forward-filling.")
        weather_df[['temperature', 'humidity']] = weather_df[['temperature', 'humidity']].ffill().bfill()

    weather_df.to_csv(args.output, index=False)
    print(f"Saved {len(weather_df)} hourly weather rows to {args.output}")
    print(weather_df.head())