import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Reutiliza la carga de tu 00_load_data.py:
# Opción A: si en 00 guardas a CSV/parquet, aquí lo lees.
# Opción B (rápida): copia/pega el bloque de carga aquí.
# Te dejo Opción B mínima: ajusta path y columnas igual que ya te funciona.

path = "PAMAP2_Dataset/Protocol/subject101.dat"
df = pd.read_csv(path, sep=r"\s+", header=None)

t = df[0].to_numpy()
activity = df[1].astype("Int64")
hr = df[2]
ax, ay, az = df[4], df[5], df[6]
acc_mag = np.sqrt(ax**2 + ay**2 + az**2)

data = pd.DataFrame({"t": t, "activity": activity, "hr": hr, "acc_mag": acc_mag})
data = data.dropna(subset=["hr", "acc_mag"]).reset_index(drop=True)

# 1) Estimar dt típico
dt = np.median(np.diff(data["t"].to_numpy()))
print("dt(mediana):", dt, "s  |  fs ~", 1.0/dt, "Hz")

# 2) Construir entrada "dinámica": quitar componente lenta (gravedad/offset)
# High-pass simple: acc_dyn = acc_mag - moving_average(acc_mag)
w = int(max(5, round(2.0 / dt)))  # ~2s de ventana, mínimo 5 muestras
acc_lp = data["acc_mag"].rolling(w, min_periods=1).mean()
acc_dyn = data["acc_mag"] - acc_lp

data["acc_dyn"] = acc_dyn

# 3) Gráficas rápidas: HR y entrada dinámica
plt.figure(figsize=(10, 6))

ax1 = plt.subplot(3, 1, 1)
ax1.plot(data["t"], data["hr"])
ax1.set_ylabel("HR (bpm)")
ax1.set_title("HR (salida) y actividad (entrada) alineadas en tiempo")
ax1.grid(True)

ax2 = plt.subplot(3, 1, 2, sharex=ax1)
ax2.plot(data["t"], data["acc_dyn"])
ax2.set_xlabel("t (s)")
ax2.set_ylabel("acc_dyn (u.a.)")
ax2.grid(True)

# 4) Ver actividad como "ground truth" de regímenes (simple)
ax3 = plt.subplot(3, 1, 3, sharex = ax1)
ax3.plot(data["t"], data["activity"].astype("float"), linewidth=1)
ax3.set_xlabel("t (s)")
ax3.set_ylabel("activity_id")
#plt.title("Activity labels (PAMAP2)")
#plt.show()

plt.tight_layout()
plt.show()

    