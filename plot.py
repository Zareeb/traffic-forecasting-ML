import matplotlib.pyplot as plt
from pathlib import Path


def main():
    # Experiment configuration
    experiment_name = "FEAT-04"

    # Replace these lists with the actual values from train.py
    train_mse = [0.4744, 0.4553, 0.4529, 0.4519, 0.4513, 0.451, 0.4507, 0.4505, 0.4503, 0.4501, 0.45, 0.4499, 0.4499, 0.4498, 0.4498, 0.4498, 0.4497, 0.4497, 0.4496, 0.4497]
    val_mse = [41.8839, 41.4327, 41.8007, 41.1153, 41.7857, 41.6978, 41.4348, 41.7624, 41.5254, 41.7628, 42.0267, 41.0964, 41.101, 41.9183, 41.6776, 41.3177, 41.4063, 41.7088, 42.3347, 41.7476]
    val_mae = [3.5862, 3.5522, 3.6626, 3.5202, 3.5953, 3.6145, 3.5093, 3.5974, 3.5642, 3.6374, 3.5597, 3.5074, 3.5509, 3.535, 3.6399, 3.5923, 3.5446, 3.5362, 3.6069, 3.5541]

    # Make sure all lists contain the same number of values
    assert len(train_mse) == len(val_mse) == len(val_mae)
    assert len(train_mse) > 0, "Enter your training results first."

    epochs = range(1, len(train_mse) + 1)

    # Create output directory
    output_dir = Path("plots")
    output_dir.mkdir(exist_ok=True)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Training and validation MSE
    axes[0].plot(epochs, train_mse, label="Training MSE")
    axes[0].plot(epochs, val_mse, label="Validation MSE")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Validation MAE
    axes[1].plot(epochs, val_mae, label="Validation MAE")

    # Highlight best epoch
    best_mae = min(val_mae)
    best_epoch = val_mae.index(best_mae) + 1

    axes[1].scatter(
        best_epoch,
        best_mae,
        color="red",
        label=f"Best MAE: {best_mae:.4f} (Epoch {best_epoch})"
    )

    axes[1].set_title("Validation MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Save figure
    fig.suptitle(experiment_name)
    fig.tight_layout()

    fig.savefig(
        output_dir / f"{experiment_name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Best Validation MAE: {best_mae:.4f}")
    print(f"Best Epoch: {best_epoch}")
    print(f"Plot saved to {output_dir / experiment_name}.png")


if __name__ == "__main__":
    main()