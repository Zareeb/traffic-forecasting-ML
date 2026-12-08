import torch

from torch import from_numpy
from torch.utils.data import DataLoader, TensorDataset

from starter_code.load_data import load_split
from models.mlp import create_mlp_model

from time import perf_counter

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
    # Load the training and validation data
    train_data = load_split("train")
    val_data = load_split("validation")

    # Prepare the datasets
    train_dataset = prepare_data(train_data)
    val_dataset = prepare_data(val_data)
    
    # Adjustable parameters
    learning_rate = 0.001
    batch_size = 1024 
    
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
    
    # Training loop
    epochs = 20 # Number of epochs for training
    start_time = perf_counter()
    
    for epoch in range(epochs):
        epoch_start_time = perf_counter()
        train_loss = train_epoch(
            model, 
            criterion, 
            train_loader, 
            optimizer
        )
        
        val_loss, val_mae = validate(model, criterion, val_loader)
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
        
if __name__ == "__main__":
    main()