import torch
import numpy as np

from torch import from_numpy
from torch.utils.data import DataLoader, TensorDataset

from starter_code.load_data import load_split
from models.mlp import create_mlp_model

from time import perf_counter
from pathlib import Path


def prepare_data(data):
    """Prepares the data for prediction by extracting valid input sequences based on the provided mask.
    
    Args:
        data (dict): A dictionary containing the input features 'X' and a 'valid_mask' indicating valid sample-sensor pairs.
    Returns:
        TensorDataset: A PyTorch TensorDataset containing the valid input features.
    """
    
    mask = data["valid_mask"]
    
    X = data["X"].transpose(0, 2, 1)[mask]
    
    return from_numpy(X)

def predict(model, data):
    X = prepare_data(data)
    mask = from_numpy(data["valid_mask"])
        
    with torch.no_grad():
        predictions = model(X)
        
    output = torch.full(
        data["X"].shape,
        float("nan"),
        dtype=torch.float32
    )
    
    output.permute(0, 2, 1)[mask] = predictions
    
    return output.numpy()
    

def main():
    model, _, _ = create_mlp_model()
    
    checkpoint = torch.load(
        Path("checkpoints") / "mlp.pt",
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    val_data = load_split("validation") 
    
    predictions = predict(model, val_data)    
    
    # Check that the predictions have the same shape as the validation targets and that the number of valid predictions matches the expected count
    assert predictions.shape == val_data["Y"].shape
    assert np.isfinite(predictions).sum() == (val_data["valid_mask"].sum() * predictions.shape[1])
    
    print("Prediction shape:", predictions.shape)
    print("Expected shape:", val_data["Y"].shape)
    
    # Check the number of valid predictions
    print("Valid predictions:", np.isfinite(predictions).sum())
    print("Expected valid predictions:", val_data["valid_mask"].sum() * 12)
    
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint MAE:", checkpoint["val_mae"])
    
    y_true = val_data["Y"].transpose(0, 2, 1)[val_data["valid_mask"]]
    y_pred = predictions.transpose(0, 2, 1)[val_data["valid_mask"]]
    
    error = np.abs(y_true - y_pred)
    mae = error.mean()
    mse = (error ** 2).mean()
    rmse = np.sqrt(mse)
    
    print(f"Computed MAE: {mae:.4f}")
    print(f"Computed MSE: {mse:.4f}")
    print(f"Computed RMSE: {rmse:.4f}")
    
    assert np.isclose(mae, checkpoint["val_mae"]), "MAE is not close to the checkpoint value."

    assert np.isclose(mse, checkpoint["val_mse"]), "MSE is not close to the checkpoint value."

if __name__ == "__main__":
    main()
