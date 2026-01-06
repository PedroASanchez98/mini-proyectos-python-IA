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

# Muestreo ~10 min => pasos por hora ~6
HORIZONS = {
    "1h": 6,
    "3h": 18,
    "6h": 36,
}

# Lags (pasos de muestreo)
TIN_LAGS = [1, 2, 3, 6, 12, 24, 36, 72, 144]  # hasta ~24h
EXO_LAGS = [0, 1, 3, 6, 12, 24, 36]           # presente + historia reciente

TRAIN_END = "2021-06-01 00:00:00+00:00"
TEST_START = "2021-06-01 00:00:00+00:00"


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


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse


def directional_accuracy(current, y_true, y_pred) -> float:
    true_dir = np.sign(y_true - current)
    pred_dir = np.sign(y_pred - current)
    return float((true_dir == pred_dir).mean())


def main():
    df = pd.read_csv(FILE_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    df = add_time_features(df)

    # Lags de interior
    for k in TIN_LAGS:
        df[f"tin_lag_{k}"] = df[TIN].shift(k)

    # Exógenas
    for k in EXO_LAGS:
        suffix = f"{k}" if k != 0 else "t"
        df[f"tout_{suffix}"] = df[TOUT].shift(k) if k != 0 else df[TOUT]
        df[f"hout_{suffix}"] = df[HOUT].shift(k) if k != 0 else df[HOUT]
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
    feats_exo = base_time_feats + tin_feats + exo_feats

    results_rows = []
    preds_out = None  # iremos acumulando

    for label, steps in HORIZONS.items():
        df[f"y_{label}"] = df[TIN].shift(-steps)

        # Filtrar por horizonte (target cambia)
        df_model = df.dropna(subset=feats_exo + [f"y_{label}", TIN]).copy()

        train = df_model[df_model[TIME_COL] < TRAIN_END]
        test = df_model[df_model[TIME_COL] >= TEST_START]

        Xtr_in = train[feats_interior].values
        Xte_in = test[feats_interior].values
        Xtr_exo = train[feats_exo].values
        Xte_exo = test[feats_exo].values

        ytr = train[f"y_{label}"].values
        yte = test[f"y_{label}"].values
        current = test[TIN].values

        # Baseline persistencia
        yhat_base = current
        mae_b, rmse_b = evaluate(yte, yhat_base)
        dir_b = directional_accuracy(current, yte, yhat_base)

        # Ridge interior-only
        ridge_in = Ridge(alpha=1.0, random_state=42)
        ridge_in.fit(Xtr_in, ytr)
        yhat_in = ridge_in.predict(Xte_in)
        mae_in, rmse_in = evaluate(yte, yhat_in)
        dir_in = directional_accuracy(current, yte, yhat_in)

        # Ridge exógenas
        ridge_exo = Ridge(alpha=1.0, random_state=42)
        ridge_exo.fit(Xtr_exo, ytr)
        yhat_exo = ridge_exo.predict(Xte_exo)
        mae_exo, rmse_exo = evaluate(yte, yhat_exo)
        dir_exo = directional_accuracy(current, yte, yhat_exo)

        results_rows += [
            {"horizon": label, "model": "baseline_persistence", "MAE": mae_b, "RMSE": rmse_b, "dir_acc": dir_b, "test_rows": len(test)},
            {"horizon": label, "model": "ridge_interior_only", "MAE": mae_in, "RMSE": rmse_in, "dir_acc": dir_in, "test_rows": len(test)},
            {"horizon": label, "model": "ridge_with_exo", "MAE": mae_exo, "RMSE": rmse_exo, "dir_acc": dir_exo, "test_rows": len(test)},
        ]

        # Guardar predicciones por horizonte para inspección
        out = test[[TIME_COL, TIN, TOUT, HOUT]].copy()
        out.rename(columns={TIN: "tin_now", TOUT: "tout_now", HOUT: "hout_now"}, inplace=True)
        out[f"y_true_{label}"] = yte
        out[f"pred_base_{label}"] = yhat_base
        out[f"pred_in_{label}"] = yhat_in
        out[f"pred_exo_{label}"] = yhat_exo

        preds_out = out if preds_out is None else preds_out.merge(out, on=[TIME_COL, "tin_now", "tout_now", "hout_now"], how="inner")

    results = pd.DataFrame(results_rows)
    print("\n=== RESULTADOS MULTI-HORIZONTE ===")
    print(results.sort_values(["horizon", "model"]).to_string(index=False))

    results.to_csv("multihorizon_metrics.csv", index=False)
    if preds_out is not None:
        preds_out.to_csv("multihorizon_predictions.csv", index=False)

    print("\nGuardado: multihorizon_metrics.csv")
    print("Guardado: multihorizon_predictions.csv")


if __name__ == "__main__":
    main()
