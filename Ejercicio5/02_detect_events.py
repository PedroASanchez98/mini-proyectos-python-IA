import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# 0) Load raw dataset and select relevant signals
# -------------------------
# Path to the PAMAP2 subject file
data_file_path = "PAMAP2_Dataset/Protocol/subject101.dat"

# PAMAP2 files are space-separated and have no header
raw_dataframe = pd.read_csv(data_file_path, sep=r"\s+", header=None)

# Time in seconds
time_seconds = raw_dataframe[0].to_numpy()

# Activity label provided by the dataset (used only as reference)
activity_label_id = raw_dataframe[1].astype("Int64")

# Observed heart rate (beats per minute)
heart_rate_bpm = raw_dataframe[2]

# 3-axis acceleration measured at the hand sensor
acceleration_x = raw_dataframe[4]
acceleration_y = raw_dataframe[5]
acceleration_z = raw_dataframe[6]

# Acceleration magnitude (orientation independent)
acceleration_magnitude = np.sqrt(
    acceleration_x**2 +
    acceleration_y**2 +
    acceleration_z**2
)

# Build clean dataframe
data = pd.DataFrame({
    "time_seconds": time_seconds,
    "activity_label_id": activity_label_id,
    "heart_rate_bpm": heart_rate_bpm,
    "acceleration_magnitude": acceleration_magnitude
})

# Remove samples with missing heart rate or acceleration
data = data.dropna(
    subset=["heart_rate_bpm", "acceleration_magnitude"]
).reset_index(drop=True)


# -------------------------
# 1) Estimate real sampling period and frequency
# -------------------------
# Compute sampling period using median for robustness

sampling_period_seconds = np.median(
    np.diff(data["time_seconds"].to_numpy())
)

sampling_frequency_hz = 1.0 / sampling_period_seconds

print(
    f"Sampling period: {sampling_period_seconds:.3f} s | "
    f"Sampling frequency: {sampling_frequency_hz:.2f} Hz"
)


# -------------------------
# 2) Remove gravity and slow orientation changes
# -------------------------
# Time scale (in seconds) considered "slow"
slow_component_time_constant_seconds = 10.0

# Convert to samples
slow_component_window_samples = int(
    max(
        5,
        round(slow_component_time_constant_seconds / sampling_period_seconds)
    )
)

# Estimate slow-varying component (gravity + orientation)
slow_acceleration_component = (
    data["acceleration_magnitude"]
    .rolling(
        window=slow_component_window_samples,
        min_periods=1
    )
    .mean()
)

# Remove slow component to isolate dynamic motion
dynamic_acceleration = (
    data["acceleration_magnitude"] -
    slow_acceleration_component
)

data["dynamic_acceleration"] = dynamic_acceleration


# -------------------------
# 3) Convert dynamic motion into activity energy (RMS)
# -------------------------
# Time window to compute motion energy
energy_window_seconds = 4.0

energy_window_samples = int(
    max(
        5,
        round(energy_window_seconds / sampling_period_seconds)
    )
)

# Root Mean Square of dynamic acceleration
motion_energy_rms = np.sqrt(
    (
        data["dynamic_acceleration"] ** 2
    )
    .rolling(
        window=energy_window_samples,
        min_periods=1
    )
    .mean()
)

data["motion_energy_rms"] = motion_energy_rms


# -------------------------
# 4) Convert dynamic motion into activity energy (RMS)
# -------------------------
# Normalize signals for correlation analysis only
normalized_motion_energy = (
    (data["motion_energy_rms"] - data["motion_energy_rms"].mean()) /
    (data["motion_energy_rms"].std() + 1e-9)
)

normalized_heart_rate = (
    (data["heart_rate_bpm"] - data["heart_rate_bpm"].mean()) /
    (data["heart_rate_bpm"].std() + 1e-9)
)

# Maximum delay to evaluate (seconds)
maximum_delay_seconds = 30.0
maximum_delay_samples = int(
    round(maximum_delay_seconds / sampling_period_seconds)
)

correlation_values = []
delay_samples = np.arange(0, maximum_delay_samples + 1)

for delay in delay_samples:
    if delay == 0:
        correlation = np.mean(
            normalized_motion_energy *
            normalized_heart_rate
        )
    else:
        correlation = np.mean(
            normalized_motion_energy[:-delay] *
            normalized_heart_rate[delay:]
        )
    correlation_values.append(correlation)

correlation_values = np.array(correlation_values)

# Select delay with maximum correlation
best_delay_samples = delay_samples[np.argmax(correlation_values)]
best_delay_seconds = best_delay_samples * sampling_period_seconds

print(
    f"Estimated delay (activity → HR): "
    f"{best_delay_seconds:.2f} s "
    f"({best_delay_samples} samples)"
)


# -------------------------
# 5) Detect activity events using hysteresis and persistence
# -------------------------

high_activity_threshold = data["motion_energy_rms"].quantile(0.65)
low_activity_threshold = data["motion_energy_rms"].quantile(0.50)

minimum_active_time_seconds = 5.0
minimum_rest_time_seconds = 5.0

minimum_active_samples = int(
    round(minimum_active_time_seconds / sampling_period_seconds)
)

minimum_rest_samples = int(
    round(minimum_rest_time_seconds / sampling_period_seconds)
)

activity_state = 0  # 0 = rest, 1 = active
activity_state_estimated = np.zeros(len(data), dtype=int)

active_counter = 0
rest_counter = 0

for index, energy_value in enumerate(data["motion_energy_rms"]):

    if activity_state == 0:  # currently resting
        if energy_value > high_activity_threshold:
            active_counter += 1
            if active_counter >= minimum_active_samples:
                activity_state = 1
                rest_counter = 0
        else:
            active_counter = 0

    else:  # currently active
        if energy_value < low_activity_threshold:
            rest_counter += 1
            if rest_counter >= minimum_rest_samples:
                activity_state = 0
                active_counter = 0
        else:
            rest_counter = 0

    activity_state_estimated[index] = activity_state

data["activity_state_estimated"] = activity_state_estimated


# -------------------------
# 6) Extract event timestamps (ON / OFF)
# -------------------------

state_changes = np.diff(
    data["activity_state_estimated"],
    prepend=data["activity_state_estimated"].iloc[0]
)

activity_start_times = data["time_seconds"].to_numpy()[state_changes == 1]
activity_end_times = data["time_seconds"].to_numpy()[state_changes == -1]

print(
    f"Detected events — "
    f"Activity ON: {len(activity_start_times)}, "
    f"Activity OFF: {len(activity_end_times)}"
)

# -------------------------
# 6b) Characterize detected active segments (for later filtering)
# -------------------------

# Build (start, end) pairs robustly
# If we start in active state, prepend a start at the beginning
if data["activity_state_estimated"].iloc[0] == 1:
    activity_start_times = np.insert(activity_start_times, 0, data["time_seconds"].iloc[0])

# If we end in active state, append an end at the end
if data["activity_state_estimated"].iloc[-1] == 1:
    activity_end_times = np.append(activity_end_times, data["time_seconds"].iloc[-1])

segment_summaries = []

pre_window_seconds = 2.0   # window before ON to estimate baseline
post_window_seconds = 2.0  # window after ON to estimate onset response

pre_window_samples = int(round(pre_window_seconds / sampling_period_seconds))
post_window_samples = int(round(post_window_seconds / sampling_period_seconds))

time_array = data["time_seconds"].to_numpy()
energy_array = data["motion_energy_rms"].to_numpy()

for segment_index, (t_start, t_end) in enumerate(zip(activity_start_times, activity_end_times)):
    # Indices for the segment
    start_idx = int(np.searchsorted(time_array, t_start, side="left"))
    end_idx = int(np.searchsorted(time_array, t_end, side="right"))

    segment_energy = energy_array[start_idx:end_idx]
    if len(segment_energy) == 0:
        continue

    duration_seconds = time_array[end_idx - 1] - time_array[start_idx]
    mean_energy = float(np.mean(segment_energy))
    peak_energy = float(np.max(segment_energy))

    # Baseline energy before event start (if available)
    baseline_start_idx = max(0, start_idx - pre_window_samples)
    baseline_energy = float(np.mean(energy_array[baseline_start_idx:start_idx])) if start_idx > 0 else float(energy_array[start_idx])

    # Energy right after onset (if available)
    onset_end_idx = min(len(energy_array), start_idx + post_window_samples)
    onset_energy = float(np.mean(energy_array[start_idx:onset_end_idx]))

    onset_jump = onset_energy - baseline_energy

    segment_summaries.append({
        "segment_index": segment_index,
        "start_time_s": float(t_start),
        "end_time_s": float(t_end),
        "duration_s": float(duration_seconds),
        "mean_energy": mean_energy,
        "peak_energy": peak_energy,
        "baseline_energy_pre_on": baseline_energy,
        "onset_energy_post_on": onset_energy,
        "onset_jump": float(onset_jump),
    })

segments_df = pd.DataFrame(segment_summaries)

# Sort by peak energy (often useful)
segments_df_sorted = segments_df.sort_values(by="peak_energy", ascending=False)

print("\nTop 10 segments by peak energy:")
print(segments_df_sorted.head(10).to_string(index=False))

print("\nSegment duration statistics (s):")
print(segments_df["duration_s"].describe().to_string())

# -------------------------
# 7) Visualization for engineering validation
# -------------------------

plt.figure(figsize=(11, 8))

# Heart rate with detected events
ax1 = plt.subplot(3, 1, 1)
ax1.plot(data["time_seconds"], data["heart_rate_bpm"], linewidth=1)
ax1.set_ylabel("Heart Rate (bpm)")
ax1.set_title("Estimated activity events vs heart rate")
ax1.grid(True)

for event_time in activity_start_times:
    ax1.axvline(event_time, linewidth=1)

for event_time in activity_end_times:
    ax1.axvline(event_time, linewidth=1)

# Motion energy and estimated activity state
ax2 = plt.subplot(3, 1, 2, sharex=ax1)
ax2.plot(data["time_seconds"], data["motion_energy_rms"], linewidth=1)
ax2.plot(
    data["time_seconds"],
    data["activity_state_estimated"] *
    data["motion_energy_rms"].max(),
    linewidth=1,
    alpha=0.6
)
ax2.axhline(high_activity_threshold, linestyle="--")
ax2.axhline(low_activity_threshold, linestyle="--")
ax2.set_ylabel("Motion energy (RMS)")
ax2.grid(True)

# Ground truth activity labels
ax3 = plt.subplot(3, 1, 3, sharex=ax1)
ax3.plot(
    data["time_seconds"],
    data["activity_label_id"].astype("float"),
    linewidth=1
)
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Activity label")
ax3.grid(True)

plt.tight_layout()
plt.show()
