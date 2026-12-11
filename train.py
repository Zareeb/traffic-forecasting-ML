import torch

from torch import from_numpy
from torch.utils.data import DataLoader, TensorDataset

from starter_code.load_data import load_split
from models.mlp import create_mlp_model
from models.standardization import fit_sensor_stats, standardize_inputs

from time import perf_counter
from pathlib import Path


def prepare_data(data, means, stds):
    """Prepare standardized inputs and original targets."""

    X, mean, std = standardize_inputs(data, means, stds)

    Y = data["Y"].transpose(0, 2, 1)[data["valid_mask"]]

    return TensorDataset(
        from_numpy(X),
        from_numpy(Y),
        from_numpy(mean),
        from_numpy(std)
    )


def train_epoch(model, criterion, loader, optimizer):
    model.train()
    total_loss = 0.0

    for X_batch, Y_batch, mean, std in loader:
        optimizer.zero_grad()

        # Standardize target speeds
        Y_batch = (Y_batch - mean) / std

        predictions = model(X_batch)
        loss = criterion(predictions, Y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(loader.dataset)


def validate(model, criterion, loader):
    model.eval()

    total_loss = 0.0
    total_absolute_error = 0.0
    total_values = 0

    with torch.no_grad():
        for X_batch, Y_batch, mean, std in loader:
            predictions = model(X_batch)

            # Convert predictions back to original speed units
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
    # Configurations
    # ------------------------------------------------
    seed = 0
    learning_rate = 0.001
    batch_size = 1024
    epochs = 20
    experiment_name = "FEAT-01"
    # ------------------------------------------------

    torch.manual_seed(seed)

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_split("train")
    val_data = load_split("validation")

    # Fit standardization statistics on training data only
    means, stds = fit_sensor_stats(train_data)

    train_dataset = prepare_data(train_data, means, stds)
    val_dataset = prepare_data(val_data, means, stds)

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

    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(val_dataset))

    model, criterion, optimizer = create_mlp_model(learning_rate)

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
                    "sensor_means": from_numpy(means),
                    "sensor_stds": from_numpy(stds),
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