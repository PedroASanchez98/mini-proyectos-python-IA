import pandas as pd
from pathlib import Path

DATA_DIR = Path("./data")
OUT_DIR = Path("./output")
OUT_DIR.mkdir(exist_ok=True)

TIME_COL = "timestamp"

SENSORS = {
    "temperature": {"min": -5, "max": 50},
    "humidity": {"min": 0, "max": 100},
    "light": {"min": 0, "max": None},
    "pH": {"min": 0, "max": 14},
    "electrical_conductivity": {"min": 0, "max": None},
}

DERIV_THRESH = {
    "temperature": 0.2,
    "humidity": 1.5,
    "pH": 0.1,
    "electrical_conductivity": 0.08,
}

FLATLINE_STD = {
    "temperature": 0.01,
    "humidity": 0.05,
    "pH": 0.01,
    "electrical_conductivity": 0.01,
}

WINDOW_DERIV = 12      # 1 minuto
WINDOW_FLAT = 60       # 5 minutos
SAT_WINDOW = 24        # 2 minutos


def load_data():
    dfs = []
    for f in sorted(DATA_DIR.glob("*.csv")):
        df = pd.read_csv(f)
        df["source_file"] = f.name
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    return df.sort_values(TIME_COL).reset_index(drop=True)


def main():
    df = load_data()

    df["dt"] = df[TIME_COL].diff().dt.total_seconds().fillna(5)

    flags = []

    # --- RANGOS ABSOLUTOS ---
    for s, lim in SENSORS.items():
        if lim["min"] is not None:
            df[f"{s}_OUT_OF_RANGE_LOW"] = df[s] < lim["min"]
            flags.append(f"{s}_OUT_OF_RANGE_LOW")

        if lim["max"] is not None:
            df[f"{s}_OUT_OF_RANGE_HIGH"] = df[s] > lim["max"]
            flags.append(f"{s}_OUT_OF_RANGE_HIGH")

    # --- DERIVADAS POR VENTANA ---
    for s, thr in DERIV_THRESH.items():
        deriv = (df[s].diff().abs() / df["dt"]).rolling(WINDOW_DERIV).mean()
        df[f"{s}_RATE_TOO_HIGH"] = deriv > thr
        flags.append(f"{s}_RATE_TOO_HIGH")

    # --- FLATLINE ---
    for s, std_thr in FLATLINE_STD.items():
        std = df[s].rolling(WINDOW_FLAT).std()
        df[f"{s}_FLATLINE"] = std < std_thr
        flags.append(f"{s}_FLATLINE")

    # --- SATURACIÓN ---
    for s in SENSORS.keys():
        roll_min = df[s].rolling(SAT_WINDOW).min()
        roll_max = df[s].rolling(SAT_WINDOW).max()
        df[f"{s}_SATURATED"] = (roll_min == roll_max)
        flags.append(f"{s}_SATURATED")

    # --- FLAG GLOBAL ---
    df["ANY_FLAG"] = df[flags].any(axis=1)

    # --- RESUMEN ---
    summary = (
        df[flags]
        .sum()
        .reset_index()
        .rename(columns={"index": "flag", 0: "count"})
        .sort_values("count", ascending=False)
    )

    df.to_csv(OUT_DIR / "telemetry_with_flags.csv", index=False)
    summary.to_csv(OUT_DIR / "events_summary.csv", index=False)

    print("Flags generados:", len(flags))
    print("\nTop flags:")
    print(summary.head(10))


if __name__ == "__main__":
    main()
