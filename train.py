import torch

from torch import from_numpy
from torch.utils.data import DataLoader, TensorDataset

from starter_code.load_data import load_split
from models.mlp import create_mlp_model
from models.standardization import fit_sensor_stats
from models.combined_features import find_neighbors, combined_inputs

from time import perf_counter
from pathlib import Path

# TO-DO:
# Dcostrings
# Typehints
# Asserts

""" 
k-stqacked m x n matrix to represent a tensor

                   <------- n ------->
                  +-------------------+
                 /                   /|
                /                   / |
               +-------------------+  |
              /                   /|  |
             /                   / |  |
            +-------------------+  |  |
            | a11  a12  ... a1n |  |  |
            | a21  a22  ... a2n |  |  +
          m |  .    .        .  |  | /
            |  .    .        .  |  |/  k
            | am1  am2  ... amn |  +
            +-------------------+ /
                                 

          Layer 1             Layer 2                  Layer l

        [ a11 ... a1n ]   [ b11 ... b1n ]          [ z11 ... z1n ]
        [ a21 ... a2n ]   [ b21 ... b2n ]          [ z21 ... z2n ]
        [  .       .  ]   [  .       .  ]   ...    [  .       .  ]
        [  .       .  ]   [  .       .  ]          [  .       .  ]
        [ am1 ... amn ]   [ bm1 ... bmn ]          [ zm1 ... zmn ]

            m x n             m x n                    m x n

        <------------------- k layers -------------------------->
    
"""

def prepare_data(data, means, stds, neighbors):
    """Prepare a tensor dataset with spatial and temporal input features.

    Args:
        data (dict): Dataset split containing traffic observations,
            target speeds, and a validity mask.
        means (np.ndarray): Sensor-specific means fitted on training data.
        stds (np.ndarray): Sensor-specific standard deviations fitted
            on training data.
        neighbors (np.ndarray): Indices of neighboring sensors.

    Returns:
        TensorDataset: Input features, target speeds, and corresponding
            sensor means and standard deviations for valid samples.
    """
    # Build the 12 current-sensor inputs, temporal features, and
    # standardized historical speeds from each neighboring sensor.
    X, mean, std = combined_inputs(
        data, means, stds, neighbors
    )

    # Align target horizons with the feature rows selected by the mask.
    Y = data["Y"].transpose(0, 2, 1)[data["valid_mask"]]

    return TensorDataset(
        from_numpy(X),
        from_numpy(Y),
        from_numpy(mean),
        from_numpy(std)
    )


def train_epoch(model, criterion, loader, optimizer):
    """Train the model for one epoch using standardized target speeds.

    Performs forward propagation, loss computation, backpropagation,
    and parameter updates for each training batch.

    Args:
        model (torch.nn.Module): MLP model to train.
        criterion (torch.nn.Module): Loss function.
        loader (DataLoader): Training data loader.
        optimizer (torch.optim.Optimizer): Model optimizer.

    Returns:
        float: Mean training loss in standardized units.
    """
    model.train()
    total_loss = 0.0

    for X_batch, Y_batch, mean, std in loader:
        optimizer.zero_grad()

        # Standardize targets with the same sensor statistics used by inputs.
        Y_batch = (Y_batch - mean) / std

        predictions = model(X_batch)
        loss = criterion(predictions, Y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(loader.dataset)


def validate(model, criterion, loader):
    """Evaluate the model on the validation dataset.

    Converts standardized predictions back to their original speed
    units before calculating validation loss and mean absolute error.
    Model parameters remain unchanged during evaluation.

    Args:
        model (torch.nn.Module): Trained MLP model.
        criterion (torch.nn.Module): Loss function.
        loader (DataLoader): Validation data loader.

    Returns:
        tuple[float, float]: Mean validation loss and mean absolute
            error in the original speed scale.
    """
    model.eval()

    total_loss = 0.0
    total_absolute_error = 0.0
    total_values = 0

    with torch.no_grad():
        for X_batch, Y_batch, mean, std in loader:
            predictions = model(X_batch)

            # Return predictions to original speed units for comparable
            # validation MSE and MAE.
            predictions = predictions * std + mean

            loss = criterion(predictions, Y_batch)

            total_loss += loss.item() * X_batch.size(0)

            total_absolute_error += (
                torch.abs(predictions - Y_batch).sum().item()
            )

            total_values += Y_batch.numel()

    return (
        total_loss / len(loader.dataset),
        total_absolute_error / total_values
    )


def main():
    """Execute the MLP training and validation pipeline.

    Loads the training and validation datasets, computes sensor-specific
    normalization statistics, identifies neighboring sensors, and
    constructs combined spatial and temporal input features.

    Initializes and trains the MLP using the configured hyperparameters,
    evaluates performance after each epoch, and saves the checkpoint
    with the lowest validation MAE.

    Reports training history, validation metrics, and execution time.
    """
    # Configurations
    # ------------------------------------------------
    seed = 0
    learning_rate = 0.001
    batch_size = 1024
    epochs = 20
    experiment_name = "FEAT-04"
    n_neighbors = 3
    # ------------------------------------------------

    # Fixed seed keeps it reproducible.
    torch.manual_seed(seed)

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_split("train")
    val_data = load_split("validation")

    # Validation sensor order must match training so statistics and
    # neighbor indices refer to the same sensors.
    assert (
        train_data["sensor_ids"] == val_data["sensor_ids"]
    ).all()

    # Calculate statistics using training data only
    means, stds = fit_sensor_stats(train_data)

    # Identify nearest sensors
    neighbors = find_neighbors(
        train_data,
        k=n_neighbors
    )

    print("Preparing training dataset...")

    train_dataset = prepare_data(
        train_data, means, stds, neighbors
    )

    print("Preparing validation dataset...")

    val_dataset = prepare_data(
        val_data, means, stds, neighbors
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    input_dim = train_dataset.tensors[0].shape[1]

    # 12 current-sensor + 3 temporal + 3 * 12 neighbor features.
    assert input_dim == 51
    assert torch.isfinite(train_dataset.tensors[0]).all()
    assert torch.isfinite(val_dataset.tensors[0]).all()

    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(val_dataset))
    print("Input dimensions:", input_dim)

    model, criterion, optimizer = create_mlp_model(
        learning_rate,
        input_dim=input_dim
    )

    print(model)

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # Track the best validation MAE so only the best checkpoint is saved.
    best_val_mae = float("inf")
    best_epoch = 0

    train_mse_history = []
    val_mse_history = []
    val_mae_history = []

    start_time = perf_counter()

    for epoch in range(epochs):
        epoch_start_time = perf_counter()

        train_loss = train_epoch(
            model,
            criterion,
            train_loader,
            optimizer
        )

        val_mse, val_mae = validate(
            model,
            criterion,
            val_loader
        )

        train_mse_history.append(round(train_loss, 4))
        val_mse_history.append(round(val_mse, 4))
        val_mae_history.append(round(val_mae, 4))

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch + 1

            # Store runtime configuration and preprocessing artifacts needed
            # to reproduce the model's inputs during prediction.
            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_mse_standardized": train_loss,
                    "val_mse": val_mse,
                    "val_mae": val_mae,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "seed": seed,
                    "input_dim": input_dim,
                    "sensor_means": from_numpy(means),
                    "sensor_stds": from_numpy(stds),
                    "neighbors": from_numpy(neighbors),
                    "sensor_ids": train_data["sensor_ids"].tolist(),
                },
                checkpoint_dir / f"{experiment_name}.pt"
            )

            print(
                f"Checkpoint saved at epoch {best_epoch} "
                f"with Validation MAE: {best_val_mae:.4f}"
            )

        elapsed_time = perf_counter() - epoch_start_time

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Standardized Train MSE: {train_loss:.4f}, "
            f"Validation MSE: {val_mse:.4f}, "
            f"Validation MAE: {val_mae:.4f}, "
            f"Time: {elapsed_time:.4f} seconds"
        )

    elapsed_time = perf_counter() - start_time

    print(f"Elapsed Time: {elapsed_time:.4f} seconds")
    print(f"Average Time per Epoch: {elapsed_time / epochs:.4f} seconds")
    print(f"Completed {epochs} epochs of training.")
    print(f"Best Validation MAE: {best_val_mae:.4f} at epoch {best_epoch}/{epochs}")

    print("\nTraining History:")
    print(f"train_mse_standardized = {train_mse_history}")
    print(f"val_mse = {val_mse_history}")
    print(f"val_mae = {val_mae_history}")


if __name__ == "__main__":
    main()