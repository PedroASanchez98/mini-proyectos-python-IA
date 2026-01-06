import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

FILE_PATH = "data/20210703_greenhouse_data_clean.csv"

TIME_COL = "created"
TIN = "greenhous_temperature_celsius"
TOUT = "online_temperature_celsius"
HOUT = "online_humidity_percentage"
LUX = "greenhouse_illuminance_lux"

# Horizonte: 6 horas ~ 36 pasos si dt ~10 min
HORIZON_STEPS = 36

# Lags (en pasos de muestreo)
# Incluimos hasta 24h (~144 pasos) para capturar ciclo diario
TIN_LAGS = [1, 2, 3, 6, 12, 24, 36, 72, 144]     # 10m..24h aprox
EXO_LAGS = [0, 1, 3, 6, 12, 24, 36]              # presente + historia reciente

# Split temporal (ajusta si quieres)
TRAIN_END = "2021-06-01 00:00:00+00:00"
TEST_START = "2021-06-01 00:00:00+00:00"


def evaluate(name: str, y_true, y_pred) -> None:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n[{name}]")
    print(f"MAE :  {mae:.3f} °C")
    print(f"RMSE:  {rmse:.3f} °C")


def directional_accuracy(current, y_true, y_pred) -> float:
    true_dir = np.sign(y_true - current)
    pred_dir = np.sign(y_pred - current)
    return float((true_dir == pred_dir).mean())


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    seconds_in_day = 24 * 3600
    sod = (df[TIME_COL].dt.hour * 3600 + df[TIME_COL].dt.minute * 60 + df[TIME_COL].dt.second).astype(int)
    angle = 2 * np.pi * (sod / seconds_in_day)
    df["tod_sin"] = np.sin(angle)
    df["tod_cos"] = np.cos(angle)

    doy = df[TIME_COL].dt.dayofyear.astype(int)
    angle_y = 2 * np.pi * (doy / 365.25)
    df["doy_sin"] = np.sin(angle_y)
    df["doy_cos"] = np.cos(angle_y)
    return df


def main():
    df = pd.read_csv(FILE_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    # Target: temperatura interior a +6h (en pasos)
    df["y_6h"] = df[TIN].shift(-HORIZON_STEPS)

    # Time features
    df = add_time_features(df)

    # Lags de T_in
    for k in TIN_LAGS:
        df[f"tin_lag_{k}"] = df[TIN].shift(k)

    # Exógenas: T_out, H_out y (opcional) lux
    for k in EXO_LAGS:
        suffix = f"{k}" if k != 0 else "t"
        df[f"tout_{suffix}"] = df[TOUT].shift(k) if k != 0 else df[TOUT]
        df[f"hout_{suffix}"] = df[HOUT].shift(k) if k != 0 else df[HOUT]
        # Lux ayuda mucho en invernaderos (proxy radiación)
        if LUX in df.columns:
            df[f"lux_{suffix}"] = df[LUX].shift(k) if k != 0 else df[LUX]

    base_time_feats = ["tod_sin", "tod_cos", "doy_sin", "doy_cos"]
    tin_feats = [f"tin_lag_{k}" for k in TIN_LAGS]
    exo_feats = []
    for k in EXO_LAGS:
        suffix = f"{k}" if k != 0 else "t"
        exo_feats += [f"tout_{suffix}", f"hout_{suffix}"]
        if LUX in df.columns:
            exo_feats += [f"lux_{suffix}"]

    feats_interior = base_time_feats + tin_feats
    feats_interior_exo = base_time_feats + tin_feats + exo_feats

    # Filtrar filas válidas
    df_model = df.dropna(subset=feats_interior_exo + ["y_6h", TIN]).copy()

    train = df_model[df_model[TIME_COL] < TRAIN_END]
    test = df_model[df_model[TIME_COL] >= TEST_START]

    print(f"Train rows: {len(train)} | Test rows: {len(test)} | Horizon: {HORIZON_STEPS} steps (~6h)")

    y_train = train["y_6h"].values
    y_test = test["y_6h"].values
    current_test = test[TIN].values  # para directional acc

    # Baseline: persistencia (T_in(t) como predicción a 6h)
    y_pred_baseline = current_test
    evaluate("Baseline (persistencia: y = T_in(t))", y_test, y_pred_baseline)
    print(f"Directional accuracy (Baseline): {directional_accuracy(current_test, y_test, y_pred_baseline)*100:.2f}%")

    # Ridge interior-only
    ridge_in = Ridge(alpha=1.0, random_state=42)
    ridge_in.fit(train[feats_interior].values, y_train)
    y_pred_in = ridge_in.predict(test[feats_interior].values)
    evaluate("Ridge (interior-only)", y_test, y_pred_in)
    print(f"Directional accuracy (Ridge interior-only): {directional_accuracy(current_test, y_test, y_pred_in)*100:.2f}%")

    # Ridge interior + exógenas
    ridge_exo = Ridge(alpha=1.0, random_state=42)
    ridge_exo.fit(train[feats_interior_exo].values, y_train)
    y_pred_exo = ridge_exo.predict(test[feats_interior_exo].values)
    evaluate("Ridge (interior + exterior + lux)", y_test, y_pred_exo)
    print(f"Directional accuracy (Ridge exógenas): {directional_accuracy(current_test, y_test, y_pred_exo)*100:.2f}%")

    # Guardar resultados
    out_cols = [TIME_COL, TIN, TOUT, HOUT]
    if LUX in df.columns:
        out_cols.append(LUX)

    out = test[out_cols].copy()
    out["y_true_6h"] = y_test
    out["pred_baseline"] = y_pred_baseline
    out["pred_ridge_interior"] = y_pred_in
    out["pred_ridge_exo"] = y_pred_exo
    out.to_csv("forecast_temp_6h_results.csv", index=False)
    print("\nGuardado: forecast_temp_6h_results.csv")


if __name__ == "__main__":
    main()
