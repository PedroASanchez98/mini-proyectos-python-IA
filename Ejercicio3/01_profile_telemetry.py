import pandas as pd
from pathlib import Path

# -------- CONFIGURACIÓN --------
DATA_DIR = Path("./data")  # carpeta donde están los CSV
TIME_COL = "timestamp"

SENSOR_COLS = [
    "temperature",
    "humidity",
    "light",
    "pH",
    "electrical_conductivity",
]

# Gap considerado "grave" (segundos)
GAP_THRESHOLD_SEC = 300  # 5 minutos
# --------------------------------


def load_all_csvs(data_dir: Path) -> pd.DataFrame:
    dfs = []

    for csv_file in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv_file)
        df["source_file"] = csv_file.name
        dfs.append(df)

    if not dfs:
        raise RuntimeError("No se encontraron CSV en la carpeta")

    return pd.concat(dfs, ignore_index=True)


def main():
    print("Cargando CSVs...")
    df = load_all_csvs(DATA_DIR)

    print(f"Filas totales: {len(df)}")
    print(f"Columnas: {list(df.columns)}")

    # --- Parse timestamp ---
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")

    n_bad_ts = df[TIME_COL].isna().sum()
    if n_bad_ts > 0:
        print(f"⚠️  Timestamps inválidos: {n_bad_ts}")

    df = df.dropna(subset=[TIME_COL])
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    # --- Análisis temporal ---
    df["dt"] = df[TIME_COL].diff().dt.total_seconds()

    print("\n--- PERFIL TEMPORAL ---")
    print(f"Primer timestamp: {df[TIME_COL].iloc[0]}")
    print(f"Último  timestamp: {df[TIME_COL].iloc[-1]}")

    print("\nIntervalos de muestreo (segundos):")
    print(df["dt"].describe(percentiles=[0.5, 0.9, 0.99]))

    gaps = df[df["dt"] > GAP_THRESHOLD_SEC]
    print(f"\nGaps > {GAP_THRESHOLD_SEC}s detectados: {len(gaps)}")

    if not gaps.empty:
        print("Ejemplo de gap:")
        print(gaps[[TIME_COL, "dt", "source_file"]].head(3))

    # --- Perfil por sensor ---
    print("\n--- PERFIL DE SENSORES ---")

    for col in SENSOR_COLS:
        print(f"\nSensor: {col}")
        series = df[col]

        print(f"  Nulos: {series.isna().sum()}")
        print(
            series.describe(
                percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]
            )
        )

        # Derivada (cambio por segundo)
        dcol = df[col].diff() / df["dt"]
        dcol = dcol.replace([float("inf"), -float("inf")], pd.NA)

        print("  Cambio por segundo (derivada):")
        print(dcol.describe(percentiles=[0.95, 0.99]))

    print("\nPerfilado completado.")


if __name__ == "__main__":
    main()
