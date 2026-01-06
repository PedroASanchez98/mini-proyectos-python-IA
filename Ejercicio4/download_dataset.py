import kagglehub

# Download latest version
path = kagglehub.dataset_download("marcelboonman/greenhouse-sensor-data-10-minute-interval")

print("Path to dataset files:", path)