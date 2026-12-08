import torch
import torch.nn as nn
import pytest

def create_mlp_model(learning_rate=0.001):
    """Creates a simple MLP model for time series forecasting."""

    model = nn.Sequential(
        nn.Linear(12, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 12)
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), 
        learning_rate
    )
    
    return model, criterion, optimizer

def main():    
    lr = 1e-2  # Example learning rate, defaults to 0.001 if not specified
    model, criterion, optimizer = create_mlp_model(lr)
    
    print(model)
    print(criterion)
    print(optimizer)
    
    X = torch.randn(1024, 12)  # Example input with 1024 samples and 12 features
    Y_pred = model(X)
    
    assert Y_pred.shape == X.shape, f"Expected output shape {X.shape}, but got {Y_pred.shape}"
    
    print("Input shape:", X.shape)
    print("Output shape:", Y_pred.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

if __name__ == "__main__":
    main()
