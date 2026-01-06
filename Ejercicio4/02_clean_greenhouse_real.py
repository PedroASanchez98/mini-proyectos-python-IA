import pandas as pd

FILE_PATH = "data/20210703_greenhouse_data.csv"
OUT_PATH = "data/20210703_greenhouse_data_clean.csv"

TIME_COL = "created"

NUM_COLS = [
    "greenhous_temperature_celsius",
    "greenhouse_humidity_percentage",
    "online_temperature_celsius",
    "online_humidity_percentage",
    "greenhouse_illuminance_lux",
    "greenhouse_total_volatile_organic_compounds_ppb",
    "greenhouse_equivalent_co2_ppm",
]

def parse_numeric(series: pd.Series) -> pd.Series:
    # Convierte coma decimal a punto y fuerza float
    return (
        series.astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .pipe(pd.to_numeric, errors="coerce")
    )

def main():
    df = pd.read_csv(FILE_PATH, sep=";")

    # Parse timestamp
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")

    # Convertir columnas numéricas
    for c in NUM_COLS:
        if c in df.columns:
            df[c] = parse_numeric(df[c])

    # Reporte rápido
    print("Tipos tras limpieza:")
    print(df[NUM_COLS].dtypes)

    print("\nNulos por columna:")
    print(df[NUM_COLS].isna().sum())

    # Guardar limpio
    df.to_csv(OUT_PATH, index=False)
    print(f"\nGuardado: {OUT_PATH}")

if __name__ == "__main__":
    main()
