import pandas as pd
import numpy as np

# Ajusta a la ruta donde descomprimiste PAMAP2
path = "PAMAP2_Dataset/Protocol/subject101.dat"

# PAMAP2 viene separado por espacios; no trae cabecera
df = pd.read_csv(path, sep=r"\s+", header=None)

# Columnas clave en PAMAP2 (convención habitual del dataset):
# 0: timestamp(s) | 1: activity_id | 2: heart_rate(bpm)
# 4..6: hand_acc_16g_x/y/z  (ojo: algunos ficheros incluyen NaNs)
t = df[0].to_numpy()
activity = df[1].astype("Int64")
hr = df[2]
ax, ay, az = df[4], df[5], df[6]

# Magnitud de aceleración (entrada u(t) aproximada)
acc_mag = np.sqrt(ax**2 + ay**2 + az**2)

data = pd.DataFrame({
    "t": t,
    "activity": activity,
    "hr": hr,
    "acc_mag": acc_mag
})

# Limpieza mínima
data = data.dropna(subset=["hr", "acc_mag"]).reset_index(drop=True)

print(data.head())
print("Duración (s):", data["t"].iloc[-1] - data["t"].iloc[0])
print("Actividades presentes:", data["activity"].dropna().unique()[:10])
