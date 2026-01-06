import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = Path("./data")
TIME_COL = "timestamp"

TARGET_COL = "temperature"
HORIZON_MIN = 60

# Features: ventanas hacia atrás (minutos)
LAG_WINDOWS_MIN = [1, 5, 15, 30, 60, 180]  # 3h para capturar tendencia larga
ROLL_WINDOWS_MIN = [5, 15, 30, 60]         # estadísticas

# Split temporal (por fecha)
TRAIN_END = "2025-03-05 23:59:59+00:00"    # días 1-5 train
TEST_START = "2025-03-06 00:00:00+00:00"   # días 6-7 test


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
    # Features útiles en agro: estacionalidad diaria
    # Usamos seno/coseno para no meter discontinuidades (23:59 -> 00:00)
    ts = df[TIME_COL]
    seconds_in_day = 24 * 3600

    # timestamp en segundos desde medianoche UTC
    sod = (ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second).astype(int)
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
        df[f"roll_mean_{m}m"] = df[TARGET_COL].rolling(w).mean()
        df[f"roll_std_{m}m"] = df[TARGET_COL].rolling(w).std()
        # pendiente aproximada: diferencia entre ahora y media de ventana / duración
        df[f"slope_{m}m"] = (df[TARGET_COL] - df[f"roll_mean_{m}m"]) / (m * 60)
    return df


def build_target(df: pd.DataFrame, dt_sec: float) -> pd.DataFrame:
    # target = media de la próxima hora
    horizon_steps = int(round((HORIZON_MIN * 60) / dt_sec))
    # rolling hacia adelante: usamos shift(-horizon_steps+1) + rolling
    # truco: rolling en la serie invertida para simular "future rolling"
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
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    print(f"\n[{name}]")
    print(f"MAE :  {mae:.4f}")
    print(f"RMSE:  {rmse:.4f}")



def main():
    df = load_all_csvs(DATA_DIR)
    dt_sec = infer_dt_seconds(df)
    print(f"dt mediana: {dt_sec:.3f} s")

    df = add_time_features(df)
    df = add_lag_features(df, dt_sec)
    df = add_rolling_features(df, dt_sec)
    df = build_target(df, dt_sec)

    # eliminar filas con NaNs creados por lags/rolling/target
    feature_cols = [c for c in df.columns if c.startswith(("tod_", "lag_", "roll_", "slope_"))]
    df_model = df.dropna(subset=feature_cols + ["y_future_mean_1h"]).copy()

    # split temporal
    train = df_model[df_model[TIME_COL] <= TRAIN_END]
    test = df_model[df_model[TIME_COL] >= TEST_START]

    X_train = train[feature_cols].values
    y_train = train["y_future_mean_1h"].values
    X_test = test[feature_cols].values
    y_test = test["y_future_mean_1h"].values

    print(f"Train rows: {len(train)} | Test rows: {len(test)} | Features: {len(feature_cols)}")

    # Baseline: "en 1h será igual que ahora"
    y_pred_baseline = test[TARGET_COL].values
    evaluate("Baseline (y = temp_actual)", y_test, y_pred_baseline)

    # Modelo 1: Ridge (regresión lineal regularizada)
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_train, y_train)
    y_pred_ridge = ridge.predict(X_test)
    evaluate("Ridge", y_test, y_pred_ridge)

    # Modelo 2: Random Forest (no lineal, robusto)
    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=12,
        min_samples_leaf=10,
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    evaluate("RandomForest", y_test, y_pred_rf)

    # Guardar predicciones para inspección
    out = test[[TIME_COL, TARGET_COL]].copy()
    out["y_true_1h_mean"] = y_test
    out["pred_baseline"] = y_pred_baseline
    out["pred_ridge"] = y_pred_ridge
    out["pred_rf"] = y_pred_rf
    out.to_csv("forecast_results_temp_1h.csv", index=False)
    print("\nGuardado: forecast_results_temp_1h.csv")

    # Métrica útil para control: ¿acierta la dirección?
    # (si en 1h la media sube o baja respecto a ahora)
    true_dir = np.sign(out["y_true_1h_mean"].values - out[TARGET_COL].values)
    pred_dir = np.sign(out["pred_rf"].values - out[TARGET_COL].values)
    direction_acc = (true_dir == pred_dir).mean()
    print(f"\nDirectional accuracy (RF): {direction_acc*100:.2f}%")

if __name__ == "__main__":
    main()
