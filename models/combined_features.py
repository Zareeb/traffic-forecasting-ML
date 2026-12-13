"""Build spatiootemporal feature tensors for traffic forecasting."""

import numpy as np
import pandas as pd

from models.standardization import standardize_inputs

# Generated with Claude (Anthropic 2026) with user input and suggestions, verified locally
def find_neighbors(data, k=3):
    """Find each sensor's ``k`` nearest geographic neighbors.

    Args:
        data (dict): Dataset containing sensor IDs in the same order as
            the feature arrays.
        k (int): Number of neighbors to return for each sensor.

    Returns:
        np.ndarray: Integer neighbor indices with shape
            ``(n_sensors, k)``.
    """

    metadata = pd.read_csv(
        "data/sensor_metadata.csv",
        dtype={"sensor_id": str}
    )

    metadata = metadata.set_index("sensor_id")
    metadata = metadata.loc[data["sensor_ids"].astype(str)]

    lat = np.radians(metadata["latitude"].to_numpy())
    lon = np.radians(metadata["longitude"].to_numpy())

    # Haversine distance between every pair of sensors
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat[:, None])
        * np.cos(lat[None, :])
        * np.sin(dlon / 2) ** 2
    )

    distances = 2 * 6371 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )

    # Exclude the sensor itself
    np.fill_diagonal(distances, np.inf)

    return np.argsort(distances, axis=1)[:, :k]


def temporal_features(data):
    """Encode time of day and weekend status for each timestamp.

    Args:
        data (dict): Dataset containing timestamp values.

    Returns:
        np.ndarray: A float32 array with sine, cosine, and weekend
            features in columns 0-2.
    """

    timestamps = pd.DatetimeIndex(data["timestamps"])

    minutes = timestamps.hour * 60 + timestamps.minute
    angle = 2 * np.pi * minutes / 1440

    return np.column_stack([
        np.sin(angle),
        np.cos(angle),
        timestamps.dayofweek >= 5
    ]).astype(np.float32)

# Generated with Claude (Anthropic 2026) with user input and suggestions, verified locally
def combined_inputs(data, means, stds, neighbors):
    """Construct standardized spatial-temporal model inputs.

    Args:
        data (dict): Dataset containing traffic observations, timestamps,
            and a validity mask.
        means (np.ndarray): Per-sensor means used for standardization.
        stds (np.ndarray): Per-sensor standard deviations used for
            standardization.
        neighbors (np.ndarray): Indices of neighboring sensors.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Combined features,
            current-sensor means, and current-sensor standard deviations.
    """

    mask = data["valid_mask"]

    sample_indices, sensor_indices = np.nonzero(mask)

    X, mean, std = standardize_inputs(
        data, means, stds
    )

    # Temporal features for each valid sample
    temporal = temporal_features(data)[sample_indices]

    # Allocate combined feature matrix
    features = np.empty(
        (len(X), 15 + 12 * neighbors.shape[1]),
        dtype=np.float32
    )

    features[:, :12] = X
    features[:, 12:15] = temporal

    # Historical speeds from neighboring sensors
    for i in range(neighbors.shape[1]):
        neighbor_indices = neighbors[sensor_indices, i]

        speeds = data["X"][
            sample_indices, :, neighbor_indices
        ]

        speeds = (
            speeds - means[neighbor_indices, None]
        ) / stds[neighbor_indices, None]

        # Missing readings become the sensor's training mean
        # (zero in standardized units)
        speeds = np.nan_to_num(
            speeds,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        start = 15 + i * 12
        features[:, start:start + 12] = speeds

    return features, mean, std