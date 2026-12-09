import torch

from torch import from_numpy
from torch.utils.data import DataLoader, TensorDataset

from starter_code.load_data import load_split
from models.mlp import create_mlp_model

from time import perf_counter
from pathlib import Path

def prepare_data(data):
    """Prepares the data for training and validation."""
    
    mask = data["valid_mask"]
    
    X = data["X"].transpose(0, 2, 1)[mask]
    Y = data["Y"].transpose(0, 2, 1)[mask]
    
    return TensorDataset(from_numpy(X), from_numpy(Y))

def train_epoch(model, criterion, loader, optimizer):
    model.train()
    total_loss = 0.0
    
    for X_batch, Y_batch in loader:
        optimizer.zero_grad() # Reset gradients
        
        predictions = model(X_batch)
        loss = criterion(predictions, Y_batch)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * X_batch.size(0)  # Accumulate loss weighted by batch size
        
    return total_loss / len(loader.dataset)

def validate(model, criterion, loader):
    
    model.eval()
    total_loss = 0.0
    total_absolute_error = 0.0
    total_values = 0
    
    with torch.no_grad():
        for X_batch, Y_batch in loader:
            predictions = model(X_batch)
            loss = criterion(predictions, Y_batch)
            total_absolute_error += torch.abs(predictions - Y_batch).sum().item()
            total_loss += loss.item() * X_batch.size(0)  # Accumulate loss weighted by batch size
            
            # Count total number of values for MAE calculation
            total_values += Y_batch.numel() 

    return total_loss / len(loader.dataset), total_absolute_error / total_values

def main():
    # Configurations
    seed = 0
    learning_rate = 0.001
    batch_size = 1024
    epochs = 20 # Number of epochs for training
    
    torch.manual_seed(seed)
    
    # Load the training and validation data
    train_data = load_split("train")
    val_data = load_split("validation")

    # Prepare the datasets
    train_dataset = prepare_data(train_data)
    val_dataset = prepare_data(val_data)
    
    # Create DataLoaders for batching
    train_loader = DataLoader(
        train_dataset, 
        batch_size, 
        shuffle=True)
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size, 
        shuffle=False)
    
    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(val_dataset))

    # Create the MLP model
    model, criterion, optimizer = create_mlp_model(learning_rate)
    
    # Initialize best validation MAE to infinity
    best_val_mae = float('inf')
    
    # Best epoch
    best_epoch = 0
    
    # Training loop
    start_time = perf_counter() #   Start timing for the entire training process
    
    # Training history
    train_mse_history = []
    val_mse_history = []
    val_mae_history = []
        
    for epoch in range(epochs):
        # Start timing for the epoch
        epoch_start_time = perf_counter()
        
        # Train the model for one epoch
        train_loss = train_epoch(
            model, 
            criterion, 
            train_loader, 
            optimizer
        )
        
        # Validate the model on the validation set
        val_loss, val_mae = validate(model, criterion, val_loader)
        
        # Append the losses and MAE to the history lists for plotting later        
        train_mse_history.append(round(train_loss, 4))
        val_mse_history.append(round(val_loss, 4))
        val_mae_history.append(round(val_mae, 4))
        
        # Checkpointing: Save the model every epochs
        # Note: This will overwrite the previous checkpoint regardless of whether the validation MAE improved or not.
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch + 1
                
            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_mse": train_loss,
                    "val_mse": val_loss,
                    "val_mae": val_mae,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                },
                Path("checkpoints") / "mlp.pt" # Not sure if this creates a directory if it doesn't exist
            )
            print(f"Checkpoint saved at epoch {best_epoch} with Validation MAE: {best_val_mae:.4f}")
        
        # Calculate elapsed time for the epoch
        elapsed_time = perf_counter() - epoch_start_time
        
        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Train MSE: {train_loss:.4f}, "
            f"Validation MSE: {val_loss:.4f}, "
            f"Validation MAE: {val_mae:.4f}, "
            f"Time: {elapsed_time:.4f} seconds"
        )        
    
    elapsed_time = perf_counter() - start_time    
    print(f"Elapsed Time: {elapsed_time:.4f} seconds")
    print(f"Average Time per Epoch: {elapsed_time / epochs:.4f} seconds")
    print(f"Completed {epochs} epochs of training.")
    print(f"Best Validation MAE: {best_val_mae:.4f} at epoch {best_epoch}/{epochs}")
    
    # Print training history for plot.py
    print("\nTraining History:")
    print(f"train_mse = {train_mse_history}")
    print(f"val_mse = {val_mse_history}")
    print(f"val_mae = {val_mae_history}")
        
if __name__ == "__main__":
    main()