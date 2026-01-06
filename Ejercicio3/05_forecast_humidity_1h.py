import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = Path("./data")
TIME_COL = "timestamp"

TARGET_COL = "humidity"
HORIZON_MIN = 60

# Features: ventanas hacia atrás (minutos)
LAG_WINDOWS_MIN = [1, 5, 15, 30, 60, 180]
ROLL_WINDOWS_MIN = [5, 15, 30, 60]

# Split temporal (por fecha)
TRAIN_END = "2025-03-05 23:59:59+00:00"
TEST_START = "2025-03-06 00:00:00+00:00"


def load_all_csvs(data_dir: Path) -> pd.DataFrame:
    dfs = []
    for f in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(f)
        df["source_file"] = f.name
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")
    df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)
    return df


def infer_dt_seconds(df: pd.DataFrame) -> float:
    dt = df[TIME_COL].diff().dt.total_seconds()
    return float(dt.median())


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    seconds_in_day = 24 * 3600
    sod = (df[TIME_COL].dt.hour * 3600 + df[TIME_COL].dt.minute * 60 + df[TIME_COL].dt.second).astype(int)
    angle = 2 * np.pi * (sod / seconds_in_day)
    df["tod_sin"] = np.sin(angle)
    df["tod_cos"] = np.cos(angle)
    return df


def add_lag_features(df: pd.DataFrame, dt_sec: float) -> pd.DataFrame:
    for m in LAG_WINDOWS_MIN:
        lag_steps = int(round((m * 60) / dt_sec))
        df[f"lag_{m}m"] = df[TARGET_COL].shift(lag_steps)
    return df


def add_rolling_features(df: pd.DataFrame, dt_sec: float) -> pd.DataFrame:
    for m in ROLL_WINDOWS_MIN:
        w = int(round((m * 60) / dt_sec))
        w = max(w, 2)
        mean_col = f"roll_mean_{m}m"
        df[mean_col] = df[TARGET_COL].rolling(w).mean()
        df[f"roll_std_{m}m"] = df[TARGET_COL].rolling(w).std()
        df[f"slope_{m}m"] = (df[TARGET_COL] - df[mean_col]) / (m * 60)
    return df


def build_target(df: pd.DataFrame, dt_sec: float) -> pd.DataFrame:
    horizon_steps = int(round((HORIZON_MIN * 60) / dt_sec))
    future_mean = (
        df[TARGET_COL]
        .iloc[::-1]
        .rolling(horizon_steps)
        .mean()
        .iloc[::-1]
        .shift(-horizon_steps + 1)
    )
    df["y_future_mean_1h"] = future_mean
    return df


def evaluate(name: str, y_true, y_pred) -> None:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n[{name}]")
    print(f"MAE :  {mae:.4f}")
    print(f"RMSE:  {rmse:.4f}")


def directional_accuracy(current, y_true, y_pred) -> float:
    true_dir = np.sign(y_true - current)
    pred_dir = np.sign(y_pred - current)
    return float((true_dir == pred_dir).mean())


def main():
    df = load_all_csvs(DATA_DIR)
    dt_sec = infer_dt_seconds(df)
    print(f"dt mediana: {dt_sec:.3f} s")

    df = add_time_features(df)
    df = add_lag_features(df, dt_sec)
    df = add_rolling_features(df, dt_sec)
    df = build_target(df, dt_sec)

    feature_cols = [c for c in df.columns if c.startswith(("tod_", "lag_", "roll_", "slope_"))]
    df_model = df.dropna(subset=feature_cols + ["y_future_mean_1h"]).copy()

    train = df_model[df_model[TIME_COL] <= TRAIN_END]
    test = df_model[df_model[TIME_COL] >= TEST_START]

    X_train = train[feature_cols].values
    y_train = train["y_future_mean_1h"].values
    X_test = test[feature_cols].values
    y_test = test["y_future_mean_1h"].values

    current_test = test[TARGET_COL].values

    print(f"Train rows: {len(train)} | Test rows: {len(test)} | Features: {len(feature_cols)}")

    # Baseline: predicción = valor actual
    y_pred_baseline = current_test
    evaluate("Baseline (y = humidity_actual)", y_test, y_pred_baseline)
    print(f"Directional accuracy (Baseline): {directional_accuracy(current_test, y_test, y_pred_baseline)*100:.2f}%")

    # Ridge
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_train, y_train)
    y_pred_ridge = ridge.predict(X_test)
    evaluate("Ridge", y_test, y_pred_ridge)
    print(f"Directional accuracy (Ridge): {directional_accuracy(current_test, y_test, y_pred_ridge)*100:.2f}%")

    out = test[[TIME_COL, TARGET_COL]].copy()
    out["y_true_1h_mean"] = y_test
    out["pred_baseline"] = y_pred_baseline
    out["pred_ridge"] = y_pred_ridge
    out.to_csv("forecast_results_humidity_1h.csv", index=False)
    print("\nGuardado: forecast_results_humidity_1h.csv")


if __name__ == "__main__":
    main()
