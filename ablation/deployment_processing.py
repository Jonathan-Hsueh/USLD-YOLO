import pandas as pd

df = pd.read_csv("deployment_simulation_results.csv")

timing_cols = ["t_classifier_ms", "t_yolo_ms", "t_postprocess_ms", "t_end_to_end_ms"]
memory_cols = ["gpu_mem_reserved_mb", "gpu_mem_peak_mb", "gpu_mem_current_mb"]

# Group by class folder, so make multiple groups
grouped = df.groupby("class_folder")

timing_means = grouped[timing_cols].mean() # this is prolly a set of tables
memory_means = grouped[memory_cols].mean()
print("\n")
summary = pd.concat([timing_means, memory_means], axis=1)
summary.index.name = "group"

print(summary.to_string())

df["mem_utilization"] = df["gpu_mem_current_mb"] / df["gpu_mem_reserved_mb"]
util_by_group = grouped["mem_utilization"].mean()
print("\nMean GPU memory utilization (current / reserved) by group:")
print(util_by_group.to_string())

# --- Memory column interpretation ---
# gpu_mem_reserved_mb: total memory PyTorch has claimed from the GPU driver in its
#   internal cache (the "reserved pool"). This is the budget line — memory is held
#   even between inference calls so it doesn't have to be re-requested from the driver.
#
# gpu_mem_peak_mb: the high-water mark of *active* allocations within a single
#   forward pass. This is what determines whether you'll OOM on a given batch.
#
# gpu_mem_current_mb: the point-in-time (sampled) active allocation — how much of
#   the reserved pool is actually occupied by live tensors at the moment of measurement.
#
# Connection via mem_utilization = current / reserved:
#   A value near 1.0 means the reserved pool is nearly fully occupied — little slack.
#   A value well below 1.0 (e.g. 0.5) means PyTorch is holding roughly twice as much
#   GPU memory from the driver as it is actively using; the gap is fragmentation /
#   cached-but-free blocks. Low utilization is normal but large gaps may indicate
#   that peak spikes forced a large reservation that normal inference doesn't fill.
