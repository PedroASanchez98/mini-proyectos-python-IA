import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any

DATA_DIR = Path("./data")
OUT_DIR = Path("./output")
OUT_DIR.mkdir(exist_ok=True)

TIME_COL = "timestamp"
SENSOR_COLS = ["temperature", "humidity", "light", "pH", "electrical_conductivity"]

# Reglas físicas (sí conviene dejarlas fijas)
ABS_LIMITS = {
    "temperature": {"min": -5, "max": 50},
    "humidity": {"min": 0, "max": 100},
    "light": {"min": 0, "max": None},
    "pH": {"min": 0, "max": 14},
    "electrical_conductivity": {"min": 0, "max": None},
}

# Ventanas en muestras (tu dt es 5s, pero no lo asumimos: lo inferimos)
WINDOW_DERIV_SEC = 60      # derivada media en 1 minuto
WINDOW_FLAT_SEC = 300      # flatline en 5 minutos
SAT_WINDOW_SEC = 120       # saturación en 2 minutos

# Factores (ajustables)
RATE_FACTOR = 1.1          # umbral = p99 * factor
FLAT_FACTOR = 0.9          # umbral = p01 * factor (más estricto)
MIN_FLAT_STD = 1e-6        # evita umbrales 0


def load_all_csvs(data_dir: Path) -> pd.DataFrame:
    dfs = []
    for f in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(f)
        df["source_file"] = f.name
        dfs.append(df)

    if not dfs:
        raise RuntimeError("No se encontraron CSV en ./data")

    df = pd.concat(dfs, ignore_index=True)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")
    df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)
    return df


def infer_dt_seconds(df: pd.DataFrame) -> float:
    dt = df[TIME_COL].diff().dt.total_seconds()
    # usamos mediana para robustez
    dt_med = float(dt.median())
    if not (dt_med > 0):
        raise RuntimeError("No se pudo inferir dt (mediana no positiva)")
    return dt_med


def rolling_window_samples(window_sec: int, dt_sec: float) -> int:
    n = int(round(window_sec / dt_sec))
    return max(n, 2)


def build_profile(df: pd.DataFrame, dt_sec: float) -> Dict[str, Any]:
    w_deriv = rolling_window_samples(WINDOW_DERIV_SEC, dt_sec)
    w_flat = rolling_window_samples(WINDOW_FLAT_SEC, dt_sec)

    profile: Dict[str, Any] = {
        "dt_sec": dt_sec,
        "windows": {"deriv_samples": w_deriv, "flat_samples": w_flat},
        "deriv_p99": {},
        "flat_std_p01": {},
    }

    # derivada instantánea: abs(diff)/dt (luego media en 1 min)
    for col in SENSOR_COLS:
        deriv_inst = df[col].diff().abs() / dt_sec
        deriv_mean = deriv_inst.rolling(w_deriv).mean()
        profile["deriv_p99"][col] = float(deriv_mean.quantile(0.99))

        std = df[col].rolling(w_flat).std()
        profile["flat_std_p01"][col] = float(std.quantile(0.01))

    return profile


def derive_thresholds(profile: Dict[str, Any]) -> Dict[str, Any]:
    thresholds: Dict[str, Any] = {
        "rate_too_high": {},
        "flatline_std": {},
    }

    for col, p99 in profile["deriv_p99"].items():
        thresholds["rate_too_high"][col] = p99 * RATE_FACTOR

    for col, p01 in profile["flat_std_p01"].items():
        thresholds["flatline_std"][col] = max(p01 * FLAT_FACTOR, MIN_FLAT_STD)

    return thresholds


def apply_flags(df: pd.DataFrame, dt_sec: float, thresholds: Dict[str, Any]) -> pd.DataFrame:
    w_deriv = rolling_window_samples(WINDOW_DERIV_SEC, dt_sec)
    w_flat = rolling_window_samples(WINDOW_FLAT_SEC, dt_sec)
    w_sat = rolling_window_samples(SAT_WINDOW_SEC, dt_sec)

    flags = []

    # Rangos absolutos
    for col, lim in ABS_LIMITS.items():
        if lim["min"] is not None:
            name = f"{col}_OUT_OF_RANGE_LOW"
            df[name] = df[col] < lim["min"]
            flags.append(name)
        if lim["max"] is not None:
            name = f"{col}_OUT_OF_RANGE_HIGH"
            df[name] = df[col] > lim["max"]
            flags.append(name)

    # Rate too high (derivada media 1 minuto)
    for col, thr in thresholds["rate_too_high"].items():
        if col == "light":
            continue  # luz cambia rápido, no es buen indicador
        deriv_inst = df[col].diff().abs() / dt_sec
        deriv_mean = deriv_inst.rolling(w_deriv).mean()
        name = f"{col}_RATE_TOO_HIGH"
        df[name] = deriv_mean > thr
        flags.append(name)

    # Flatline
    for col, std_thr in thresholds["flatline_std"].items():
        name = f"{col}_FLATLINE"
        df[name] = df[col].rolling(w_flat).std() < std_thr
        flags.append(name)

    # Saturación (constante en ventana)
    for col in SENSOR_COLS:
        name = f"{col}_SATURATED"
        roll_min = df[col].rolling(w_sat).min()
        roll_max = df[col].rolling(w_sat).max()
        df[name] = (roll_min == roll_max)
        flags.append(name)

    df["ANY_FLAG"] = df[flags].any(axis=1)
    df.attrs["flags"] = flags  # para devolver lista si quieres
    return df


def summarize_flags(df: pd.DataFrame, flags) -> pd.DataFrame:
    summary = (
        df[flags]
        .sum()
        .reset_index()
        .rename(columns={"index": "flag", 0: "count"})
        .sort_values("count", ascending=False)
    )
    summary["pct"] = (summary["count"] / len(df) * 100.0).round(3)
    return summary


def main():
    df = load_all_csvs(DATA_DIR)
    dt_sec = infer_dt_seconds(df)

    print(f"dt inferido (mediana): {dt_sec:.3f} s")
    profile = build_profile(df, dt_sec)
    thresholds = derive_thresholds(profile)

    # Guardar perfil y umbrales (muy útil en industria)
    (OUT_DIR / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    (OUT_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    df_flagged = apply_flags(df, dt_sec, thresholds)
    flags = df_flagged.attrs["flags"]

    summary = summarize_flags(df_flagged, flags)

    df_flagged.to_csv(OUT_DIR / "telemetry_with_flags.csv", index=False)
    summary.to_csv(OUT_DIR / "events_summary.csv", index=False)

    print("\nTop flags:")
    print(summary.head(10))
    print(f"ANY_FLAG True: {(df_flagged['ANY_FLAG'].mean()*100):.3f}%")
    print("Filas con 2+ flags:", (df_flagged[flags].sum(axis=1) >= 2).mean()*100)



if __name__ == "__main__":
    main()
