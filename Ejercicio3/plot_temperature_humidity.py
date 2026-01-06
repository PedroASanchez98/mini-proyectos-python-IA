import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Ruta donde están los CSV
DATA_DIR = Path("./data")  # cambia a "." si están en la misma carpeta

# Cargar todos los CSV
dfs = []
for f in sorted(DATA_DIR.glob("*.csv")):
    df_tmp = pd.read_csv(f)
    dfs.append(df_tmp)

df = pd.concat(dfs, ignore_index=True)

# Parse timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values("timestamp")

df_10min = df.set_index("timestamp").resample("10min").mean().reset_index()

plt.figure()
plt.plot(df_10min["timestamp"], df_10min["temperature"])
plt.title("Temperature resampled at 15 min")
plt.show()


# --------- TEMPERATURA ---------
plt.figure()
plt.plot(df["timestamp"], df["temperature"])
plt.xlabel("Time")
plt.ylabel("Temperature (°C)")
plt.title("Temperature – Full dataset")
plt.show()

# --------- HUMEDAD ---------
plt.figure()
plt.plot(df["timestamp"], df["humidity"])
plt.xlabel("Time")
plt.ylabel("Humidity (%RH)")
plt.title("Humidity – Full dataset")
plt.show()
