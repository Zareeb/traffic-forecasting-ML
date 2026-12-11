import numpy as np


def fit_sensor_stats(data):
    """Calculate per-sensor statistics from valid training inputs."""

    X = data["X"]
    mask = data["valid_mask"]
    n_sensors = X.shape[2]

    means = np.zeros(n_sensors, dtype=np.float32)
    stds = np.ones(n_sensors, dtype=np.float32)

    for sensor in range(n_sensors):
        values = X[mask[:, sensor], :, sensor]

        if values.size > 0:
            means[sensor] = values.mean()
            stds[sensor] = values.std()

    # Prevent division by zero
    stds[stds < 1e-6] = 1.0

    return means, stds


def standardize_inputs(data, means, stds):
    mask = data["valid_mask"]

    X = data["X"].transpose(0, 2, 1)[mask]

    # Identify the sensor associated with each valid example
    sensor_indices = np.nonzero(mask)[1]

    mean = means[sensor_indices, None]
    std = stds[sensor_indices, None]

    X = (X - mean) / std

    return X, mean, std