import pandas as pd
import matplotlib.pyplot as plt

FILE_PATH = "data/20210703_greenhouse_data_clean.csv"
TIME_COL = "created"

TIN = "greenhous_temperature_celsius"
TOUT = "online_temperature_celsius"
HOUT = "online_humidity_percentage"


def main():
    df = pd.read_csv(FILE_PATH)

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    df = df.sort_values(TIME_COL)

    print("\n--- PERFIL TEMPERATURAS ---")
    print("\nInterior:")
    print(df[TIN].describe())

    print("\nExterior:")
    print(df[TOUT].describe())

    # Visualización (downsample para claridad)
    df_plot = df[[TIME_COL, TIN, TOUT, HOUT]].dropna().copy()

    # Resample a 1h para visualizar tendencias
    df_plot = (
        df_plot
        .set_index(TIME_COL)
        .resample("1H")
        .mean()
        .reset_index()
    )

    # Plot temperatura
    plt.figure()
    plt.plot(df_plot[TIME_COL], df_plot[TIN], label="Inside")
    plt.plot(df_plot[TIME_COL], df_plot[TOUT], label="Outside")
    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.title("Greenhouse temperature: inside vs outside (1h mean)")
    plt.legend()
    plt.show()

    # Plot humedad exterior
    plt.figure()
    plt.plot(df_plot[TIME_COL], df_plot[HOUT])
    plt.xlabel("Time")
    plt.ylabel("Humidity (%)")
    plt.title("Outside humidity (1h mean)")
    plt.show()


if __name__ == "__main__":
    main()
