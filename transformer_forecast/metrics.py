import numpy as np

def rmse(y_true, y_pred):
    """Root Mean Squared Error — penalizes large errors more heavily."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):
    """Mean Absolute Error — average magnitude of error, same units as data."""
    return np.mean(np.abs(y_true - y_pred))

def mape(y_true, y_pred):
    """Mean Absolute Percentage Error — error as a %, good for cross-paper comparison."""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def evaluate_all(y_true, y_pred, model_name="Model"):
    """Run all three metrics at once and print a clean summary."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    r = rmse(y_true, y_pred)
    m = mae(y_true, y_pred)
    p = mape(y_true, y_pred)

    print(f"\n=== {model_name} Performance ===")
    print(f"RMSE: {r:.2f}")
    print(f"MAE:  {m:.2f}")
    print(f"MAPE: {p:.2f}%")

    return {"rmse": r, "mae": m, "mape": p}