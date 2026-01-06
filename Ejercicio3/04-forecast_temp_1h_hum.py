import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = Path("./data")
TIME_COL = "timestamp"

HORIZON_MIN = 60

TRAIN_END = "2025-03-05 23:59:59+00:00"
TEST_START = "2025-03-06 00:00:00+00:00"

# Ventanas hacia atrás (minutos)
LAG_WINDOWS_MIN = [1, 5, 15, 30, 60, 180]
ROLL_WINDOWS_MIN = [5, 15, 30, 60]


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
    return float(df[TIME_COL].diff().dt.total_seconds().median())


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    seconds_in_day = 24 * 3600
    sod = (df[TIME_COL].dt.hour * 3600 + df[TIME_COL].dt.minute * 60 + df[TIME_COL].dt.second).astype(int)
    angle = 2 * np.pi * (sod / seconds_in_day)
    df["tod_sin"] = np.sin(angle)
    df["tod_cos"] = np.cos(angle)
    return df


def add_lag_and_roll_features(df: pd.DataFrame, col: str, dt_sec: float, prefix: str) -> pd.DataFrame:
    # Lags
    for m in LAG_WINDOWS_MIN:
        lag_steps = int(round((m * 60) / dt_sec))
        df[f"{prefix}_lag_{m}m"] = df[col].shift(lag_steps)

    # Rolling stats + slope
    for m in ROLL_WINDOWS_MIN:
        w = max(int(round((m * 60) / dt_sec)), 2)
        mean_col = f"{prefix}_roll_mean_{m}m"
        df[mean_col] = df[col].rolling(w).mean()
        df[f"{prefix}_roll_std_{m}m"] = df[col].rolling(w).std()
        df[f"{prefix}_slope_{m}m"] = (df[col] - df[mean_col]) / (m * 60)

    return df


def build_target_future_mean(df: pd.DataFrame, target_col: str, dt_sec: float) -> pd.Series:
    horizon_steps = int(round((HORIZON_MIN * 60) / dt_sec))
    future_mean = (
        df[target_col]
        .iloc[::-1]
        .rolling(horizon_steps)
        .mean()
        .iloc[::-1]
        .shift(-horizon_steps + 1)
    )
    return future_mean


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

    # Features temperatura
    df = add_lag_and_roll_features(df, col="temperature", dt_sec=dt_sec, prefix="t")
    # Features humedad
    df = add_lag_and_roll_features(df, col="humidity", dt_sec=dt_sec, prefix="h")

    # Target: media futura 1h de temperatura
    df["y_future_mean_1h"] = build_target_future_mean(df, "temperature", dt_sec)

    # Conjunto de features
    time_feats = ["tod_sin", "tod_cos"]
    temp_feats = [c for c in df.columns if c.startswith("t_")]
    hum_feats = [c for c in df.columns if c.startswith("h_")]

    feature_temp_only = time_feats + temp_feats
    feature_temp_hum = time_feats + temp_feats + hum_feats

    # Filtrar filas válidas
    df_model = df.dropna(subset=feature_temp_hum + ["y_future_mean_1h"]).copy()

    train = df_model[df_model[TIME_COL] <= TRAIN_END]
    test = df_model[df_model[TIME_COL] >= TEST_START]

    y_train = train["y_future_mean_1h"].values
    y_test = test["y_future_mean_1h"].values
    current_temp_test = test["temperature"].values

    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(f"Features temp-only: {len(feature_temp_only)} | temp+hum: {len(feature_temp_hum)}")

    # Baseline
    y_pred_baseline = current_temp_test
    evaluate("Baseline (y = temp_actual)", y_test, y_pred_baseline)
    print(f"Directional accuracy (Baseline): {directional_accuracy(current_temp_test, y_test, y_pred_baseline)*100:.2f}%")

    # Ridge temp-only
    ridge_t = Ridge(alpha=1.0, random_state=42)
    ridge_t.fit(train[feature_temp_only].values, y_train)
    y_pred_ridge_t = ridge_t.predict(test[feature_temp_only].values)
    evaluate("Ridge (temp-only)", y_test, y_pred_ridge_t)
    print(f"Directional accuracy (Ridge temp-only): {directional_accuracy(current_temp_test, y_test, y_pred_ridge_t)*100:.2f}%")

    # Ridge temp+hum
    ridge_th = Ridge(alpha=1.0, random_state=42)
    ridge_th.fit(train[feature_temp_hum].values, y_train)
    y_pred_ridge_th = ridge_th.predict(test[feature_temp_hum].values)
    evaluate("Ridge (temp+hum)", y_test, y_pred_ridge_th)
    print(f"Directional accuracy (Ridge temp+hum): {directional_accuracy(current_temp_test, y_test, y_pred_ridge_th)*100:.2f}%")

    # RandomForest temp+hum (opcional)
    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=12,
        min_samples_leaf=10,
    )
    rf.fit(train[feature_temp_hum].values, y_train)
    y_pred_rf = rf.predict(test[feature_temp_hum].values)
    evaluate("RandomForest (temp+hum)", y_test, y_pred_rf)
    print(f"Directional accuracy (RF temp+hum): {directional_accuracy(current_temp_test, y_test, y_pred_rf)*100:.2f}%")

    # Guardar resultados para comparar
    out = test[[TIME_COL, "temperature", "humidity"]].copy()
    out["y_true_1h_mean"] = y_test
    out["pred_baseline"] = y_pred_baseline
    out["pred_ridge_temp_only"] = y_pred_ridge_t
    out["pred_ridge_temp_hum"] = y_pred_ridge_th
    out["pred_rf_temp_hum"] = y_pred_rf
    out.to_csv("forecast_results_temp_1h_with_humidity.csv", index=False)
    print("\nGuardado: forecast_results_temp_1h_with_humidity.csv")


if __name__ == "__main__":
    main()
