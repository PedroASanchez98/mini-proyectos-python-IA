import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

FILE_PATH = "data/20210703_greenhouse_data_clean.csv"

TIME_COL = "created"
TIN = "greenhous_temperature_celsius"

HORIZON_STEPS = 36  # ~6h (10 min sampling)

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


def main():
    df = pd.read_csv(FILE_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    df = add_time_features(df)
    df["y_6h"] = df[TIN].shift(-HORIZON_STEPS)

    # Model datasets
    time_feats = ["tod_sin", "tod_cos", "doy_sin", "doy_cos"]
    df_model = df.dropna(subset=time_feats + ["y_6h", TIN]).copy()

    train = df_model[df_model[TIME_COL] < TRAIN_END]
    test = df_model[df_model[TIME_COL] >= TEST_START]

    ytr = train["y_6h"].values
    yte = test["y_6h"].values
    current = test[TIN].values

    print(f"Train rows: {len(train)} | Test rows: {len(test)} | Horizon: ~6h")

    # A) Baseline persistence
    yhat_base = current
    evaluate("Baseline (persistencia: y = T_in(t))", yte, yhat_base)
    print(f"Directional accuracy (Baseline): {directional_accuracy(current, yte, yhat_base)*100:.2f}%")

    # B) Time-only Ridge
    ridge_time = Ridge(alpha=1.0, random_state=42)
    ridge_time.fit(train[time_feats].values, ytr)
    yhat_time = ridge_time.predict(test[time_feats].values)
    evaluate("Ridge (time-only)", yte, yhat_time)
    print(f"Directional accuracy (time-only): {directional_accuracy(current, yte, yhat_time)*100:.2f}%")

    # C) Time + current T_in(t)
    feats_time_current = time_feats + ["tin_now"]
    train_tc = train.copy()
    test_tc = test.copy()
    train_tc["tin_now"] = train_tc[TIN]
    test_tc["tin_now"] = test_tc[TIN]

    ridge_tc = Ridge(alpha=1.0, random_state=42)
    ridge_tc.fit(train_tc[feats_time_current].values, ytr)
    yhat_tc = ridge_tc.predict(test_tc[feats_time_current].values)
    evaluate("Ridge (time + current T_in)", yte, yhat_tc)
    print(f"Directional accuracy (time+current): {directional_accuracy(current, yte, yhat_tc)*100:.2f}%")

    # Guardar para inspección
    out = test[[TIME_COL, TIN]].copy()
    out["y_true_6h"] = yte
    out["pred_baseline"] = yhat_base
    out["pred_time_only"] = yhat_time
    out["pred_time_current"] = yhat_tc
    out.to_csv("time_only_vs_state_6h.csv", index=False)
    print("\nGuardado: time_only_vs_state_6h.csv")


if __name__ == "__main__":
    main()
