import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data_file_path = "PAMAP2_Dataset/Protocol/subject101.dat"
raw_dataframe = pd.read_csv(data_file_path, sep=r"\s+", header=None)

time_seconds = raw_dataframe[0].to_numpy()
activity_label_id = raw_dataframe[1].astype("Int64")
heart_rate_bpm = raw_dataframe[2]

acceleration_x = raw_dataframe[4]
acceleration_y = raw_dataframe[5]
acceleration_z = raw_dataframe[6]

acceleration_magnitude = np.sqrt(
    acceleration_x**2 +
    acceleration_y**2 +
    acceleration_z**2
)

data = pd.DataFrame({
    "time_seconds": time_seconds,
    "activity_label_id": activity_label_id,
    "heart_rate_bpm": heart_rate_bpm,
    "acceleration_magnitude": acceleration_magnitude
})

data = data.dropna(
    subset=["heart_rate_bpm", "acceleration_magnitude"]
).reset_index(drop=True)

sampling_period_seconds = np.median(
    np.diff(data["time_seconds"].to_numpy())
)

sampling_frequency_hz = 1.0 / sampling_period_seconds

print(
    f"Sampling period: {sampling_period_seconds:.3f} s | "
    f"Sampling frequency: {sampling_frequency_hz:.2f} Hz"
)

# --- remove slow component (gravity + orientation) ---
slow_component_time_constant_seconds = 10.0
slow_component_window_samples = int(
    max(
        5,
        round(slow_component_time_constant_seconds / sampling_period_seconds)
    )
)

slow_acceleration_component = (
    data["acceleration_magnitude"]
    .rolling(window=slow_component_window_samples, min_periods=1)
    .mean()
)

dynamic_acceleration = (
    data["acceleration_magnitude"] -
    slow_acceleration_component
)

# --- motion energy (RMS) ---
energy_window_seconds = 4.0
energy_window_samples = int(
    max(
        5,
        round(energy_window_seconds / sampling_period_seconds)
    )
)

motion_energy_rms = np.sqrt(
    (dynamic_acceleration ** 2)
    .rolling(window=energy_window_samples, min_periods=1)
    .mean()
)

data["motion_energy_rms"] = motion_energy_rms

# Sensitivity of physiological load to activity
activity_gain_alpha = 0.015

# Recovery rate (how fast the system relaxes)
recovery_rate_beta = 0.01

# Process noise variance (how unpredictable physiology is)
process_noise_variance = 0.05

# Measurement noise variance (heart rate sensor + variability)
measurement_noise_variance = 4.0

number_of_samples = len(data)

# Estimated latent state over time
estimated_physiological_state = np.zeros(number_of_samples)

# Estimation uncertainty (variance)
state_uncertainty = np.zeros(number_of_samples)

# Initial state guess
estimated_physiological_state[0] = data["heart_rate_bpm"].iloc[0]
state_uncertainty[0] = 10.0

for k in range(1, number_of_samples):

    # -----------------
    # Prediction step
    # -----------------
    predicted_state = (
        estimated_physiological_state[k-1]
        + activity_gain_alpha * data["motion_energy_rms"].iloc[k-1]
        - recovery_rate_beta * estimated_physiological_state[k-1]
    )

    predicted_uncertainty = (
        state_uncertainty[k-1]
        + process_noise_variance
    )

    # -----------------
    # Update step
    # -----------------
    kalman_gain = (
        predicted_uncertainty /
        (predicted_uncertainty + measurement_noise_variance)
    )

    measurement_residual = (
        data["heart_rate_bpm"].iloc[k] -
        predicted_state
    )

    updated_state = (
        predicted_state +
        kalman_gain * measurement_residual
    )

    updated_uncertainty = (
        (1.0 - kalman_gain) *
        predicted_uncertainty
    )

    estimated_physiological_state[k] = updated_state
    state_uncertainty[k] = updated_uncertainty

plt.figure(figsize=(11, 6))

plt.plot(
    data["time_seconds"],
    data["heart_rate_bpm"],
    label="Observed heart rate",
    alpha=0.6
)

plt.plot(
    data["time_seconds"],
    estimated_physiological_state,
    label="Estimated physiological load (latent state)",
    linewidth=2
)

plt.xlabel("Time (s)")
plt.ylabel("Heart rate / latent load (a.u.)")
plt.title("Kalman filter: observed HR vs latent physiological state")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

residual = data["heart_rate_bpm"].to_numpy() - estimated_physiological_state

plt.figure(figsize=(11, 3))
plt.plot(data["time_seconds"], residual)
plt.xlabel("Time (s)")
plt.ylabel("Residual (HR - estimated state)")
plt.title("Measurement residual (basis for anomaly detection)")
plt.grid(True)
plt.tight_layout()
plt.show()
