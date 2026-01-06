import numpy as np
import pandas as pd

FILE_PATH = "data/20210703_greenhouse_data_clean.csv"

TIME_COL = "created"
TIN = "greenhous_temperature_celsius"

# Ventana física (en muestras)
# 3 = ~30 min | 6 = ~1h
WINDOW = 3

# Umbrales físicos (°C / hora)
RATE_UP = 5.0
RATE_DOWN = -5.0


def main():
    df = pd.read_csv(FILE_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    # dt medio en horas
    dt_h = df[TIME_COL].diff().dt.total_seconds().median() / 3600.0

    # Pendiente robusta: diferencia sobre ventana
    df["dT_dt_robust"] = (
        df[TIN].diff(WINDOW) / (WINDOW * dt_h)
    )

    # Eventos
    df["EVENT_RATE_UP"] = df["dT_dt_robust"] > RATE_UP
    df["EVENT_RATE_DOWN"] = df["dT_dt_robust"] < RATE_DOWN

    print("Eventos robustos:")
    print("  Subidas rápidas:", df["EVENT_RATE_UP"].sum())
    print("  Bajadas rápidas:", df["EVENT_RATE_DOWN"].sum())

    out_cols = [TIME_COL, TIN, "dT_dt_robust", "EVENT_RATE_UP", "EVENT_RATE_DOWN"]
    df[out_cols].to_csv("output/rate_events_temperature_robust.csv", index=False)
    print("\nGuardado: rate_events_temperature_robust.csv")


if __name__ == "__main__":
    main()
