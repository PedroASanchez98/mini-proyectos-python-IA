import pandas as pd

FILE_PATH = "data/20210703_greenhouse_data.csv"

TIME_COL = "created"

COLS = [
    "greenhous_temperature_celsius",   # <- nombre real
    "greenhouse_humidity_percentage",
    "online_temperature_celsius",
    "online_humidity_percentage",
]



def main():
    df = pd.read_csv(FILE_PATH, sep=";")

    print("Columnas:")
    print(df.columns.tolist())

    # Parse timestamp
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")
    df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)

    print("\nRango temporal:")
    print(df[TIME_COL].iloc[0], "->", df[TIME_COL].iloc[-1])

    # Inferir muestreo
    df["dt"] = df[TIME_COL].diff().dt.total_seconds()

    print("\nIntervalo de muestreo (s):")
    print(df["dt"].describe())

    # Perfil básico de sensores
    print("\n--- PERFIL DE VARIABLES ---")
    for c in COLS:
        print(f"\n{c}")
        print(df[c].describe())

    # Gaps grandes
    gaps = df[df["dt"] > 1800]  # > 30 min
    print(f"\nGaps > 30 min: {len(gaps)}")

    if not gaps.empty:
        print(gaps[[TIME_COL, "dt"]].head())


if __name__ == "__main__":
    main()
