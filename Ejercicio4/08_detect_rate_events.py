import numpy as np
import pandas as pd

FILE_PATH = "data/20210703_greenhouse_data_clean.csv"

TIME_COL = "created"
TIN = "greenhous_temperature_celsius"

# Umbrales físicos (ajustables)
# °C por hora (más intuitivo que por segundo)
RATE_HIGH = 3.0     # subida rápida
RATE_LOW  = -3.0    # bajada rápida

def main():
    df = pd.read_csv(FILE_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    # dt en horas
    dt_hours = df[TIME_COL].diff().dt.total_seconds() / 3600.0

    # derivada
    df["dT_dt"] = df[TIN].diff() / dt_hours

    # eventos
    df["EVENT_RATE_UP"] = df["dT_dt"] > RATE_HIGH
    df["EVENT_RATE_DOWN"] = df["dT_dt"] < RATE_LOW

    print("Eventos detectados:")
    print("  Subidas rápidas:", df["EVENT_RATE_UP"].sum())
    print("  Bajadas rápidas:", df["EVENT_RATE_DOWN"].sum())

    # Guardar
    out_cols = [TIME_COL, TIN, "dT_dt", "EVENT_RATE_UP", "EVENT_RATE_DOWN"]
    df[out_cols].to_csv("rate_events_temperature.csv", index=False)
    print("\nGuardado: rate_events_temperature.csv")

if __name__ == "__main__":
    main()
