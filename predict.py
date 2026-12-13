import torch
import numpy as np

from torch import from_numpy
from pathlib import Path

from starter_code.load_data import load_split
from starter_code.create_submission import build_submission
from evaluation.metrics import compute_all_metrics
from models.mlp import create_mlp_model
from models.combined_features import combined_inputs


def prepare_data(data, means, stds, neighbors):
    """Build tensors for the model's spatiotemporal input features.

    Args:
        data (dict): Dataset split containing input observations and
            a validity mask.
        means (np.ndarray): Per-sensor means from the training split.
        stds (np.ndarray): Per-sensor standard deviations from the
            training split.
        neighbors (np.ndarray): Indices of nearest sensors for each
            sensor.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Model inputs,
            target means, and target standard deviations.
    """
    X, mean, std = combined_inputs(
        data, means, stds, neighbors
    )

    return from_numpy(X), from_numpy(mean), from_numpy(std)


def predict(model, data, means, stds, neighbors):
    """Generate predictions for valid samples.

    Args:
        model (torch.nn.Module): Trained forecasting model (train.py).
        data (dict): Dataset split containing input observations and
            a validity mask.
        means (np.ndarray): Per-sensor means from the training split.
        stds (np.ndarray): Per-sensor standard deviations from the
            training split.
        neighbors (np.ndarray): Indices of nearest sensors for each
            sensor.

    Returns:
        np.ndarray: Predictions shaped like ``data["X"]`` with NaN
            values where the validity mask is false.
    """
    X, mean, std = prepare_data(
        data, means, stds, neighbors
    )

    mask = from_numpy(data["valid_mask"])

    with torch.no_grad():
        predictions = model(X)

        predictions = predictions * std + mean

    output = torch.full(
        data["X"].shape,
        float("nan"),
        dtype=torch.float32
    )

    output.permute(0, 2, 1)[mask] = predictions

    return output.numpy()


def main():
    """Load the checkpoint, validate predictions, and create a submission."""
    
    # Load the trained model checkpoint
    checkpoint_name = "FEAT-04.pt"
    checkpoint = torch.load(
        Path("checkpoints") / checkpoint_name,
        map_location="cpu",
        weights_only=True
    )

    # Construct the model. Similar to training butdiscards criterion and optimizer
    model, criterion, optimizer = create_mlp_model(
        input_dim=checkpoint["input_dim"]
    )

    means = checkpoint["sensor_means"].numpy()
    stds = checkpoint["sensor_stds"].numpy()
    neighbors = checkpoint["neighbors"].numpy()

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Validation data
    # ------------------------------------------------------

    val_data = load_split("validation")

    assert np.array_equal(
        val_data["sensor_ids"],
        checkpoint["sensor_ids"]
    )

    predictions = predict(
        model, val_data, means, stds, neighbors
    )

    assert predictions.shape == val_data["Y"].shape

    assert (
        np.isfinite(predictions).sum()
        == val_data["valid_mask"].sum() * predictions.shape[1]
    )

    print("Prediction shape:", predictions.shape)
    print("Expected shape:", val_data["Y"].shape)

    print("Valid predictions:", np.isfinite(predictions).sum())
    print("Expected valid predictions:", val_data["valid_mask"].sum() * 12)
    
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint MAE:", checkpoint["val_mae"])

    # Compute metrics for valid predictions
    y_true = val_data["Y"].transpose(0, 2, 1)[val_data["valid_mask"]]
    y_pred = predictions.transpose(0, 2, 1)[val_data["valid_mask"]]

    error = np.abs(y_true - y_pred)
    mae = error.mean()
    mse = (error ** 2).mean()
    rmse = np.sqrt(mse)

    # Verify checkpoint metrics
    assert np.isclose(mae, checkpoint["val_mae"]), \
        "MAE is not close to the checkpoint value."

    assert np.isclose(mse, checkpoint["val_mse"]), \
        "MSE is not close to the checkpoint value."

    print(f"Computed MAE: {mae:.4f}")
    print(f"Computed MSE: {mse:.4f}")
    print(f"Computed RMSE: {rmse:.4f}")

    # Test data
    # ------------------------------------------------------

    test_data = load_split("test_features")

    assert np.array_equal(
        test_data["sensor_ids"],
        checkpoint["sensor_ids"]
    )

    test_predictions = predict(
        model, test_data, means, stds, neighbors
    )

    assert test_predictions.shape == test_data["X"].shape

    assert (
        np.isfinite(test_predictions).sum()
        == test_data["valid_mask"].sum() * test_predictions.shape[1]
    )

    print("Test prediction shape:", test_predictions.shape)
    print("Valid test predictions:", np.isfinite(test_predictions).sum())

    # Generate submission
    # ------------------------------------------------------

    build_submission(
        test_predictions,
        out_path="submission_FEAT-04.csv"
    )

    metrics = compute_all_metrics(y_true, y_pred)

    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")


if __name__ == "__main__":
    main()
    