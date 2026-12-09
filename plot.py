import matplotlib.pyplot as plt
from pathlib import Path


def main():
    # Experiment configuration
    experiment_name = "Testing"

    # Replace these lists with the actual values from train.py
    train_mse = [74.2255, 51.8418, 51.633, 51.4994, 51.4066, 51.3478, 51.2779, 51.2322, 51.1907, 51.1656, 51.1459, 51.1356, 51.0856, 51.0779, 51.0459, 51.0262, 51.0048, 51.0001, 50.9698, 50.9571]
    val_mse = [48.5645, 48.5541, 48.1579, 48.0859, 48.0752, 47.9628, 48.063, 47.8009, 47.8362, 47.7163, 47.7473, 48.1056, 48.013, 47.6153, 47.9469, 48.0312, 47.7292, 47.6134, 48.1977, 47.5219]
    val_mae = [3.7472, 3.8416, 3.7363, 3.6982, 3.6526, 3.6988, 3.6368, 3.8321, 3.7342, 3.7328, 3.8598, 3.5989, 3.6716, 3.8247, 3.6445, 3.6348, 3.8878, 3.7441, 3.6016, 3.641]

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