import torch
import torch.nn as nn

def create_mlp_model(learning_rate: float = 0.001) -> tuple[nn.Module, nn.Module, torch.optim.Optimizer]:
    """Creates a simple MLP model for time series forecasting.
    
    Args:
        learning_rate (float): The learning rate for the optimizer.
        
    Returns:
        model (nn.Module): The MLP model.
        criterion (nn.Module): The loss function.
        optimizer (torch.optim.Optimizer): The optimizer for training.
    """

    model = nn.Sequential(
        nn.Linear(12, 256),
        nn.ReLU(),
        
        nn.Linear(256, 128),
        nn.ReLU(),
        
        nn.Linear(128, 64),
        nn.ReLU(),
        
        nn.Linear(64, 12)
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-3
    )
    
    return model, criterion, optimizer

def main():
    "For testing purposes"
    print(f"Testing MLP model creation...")

    model, criterion, optimizer = create_mlp_model()
    
    print(f"Model:\n {model}")
    print(f"Criterion:\n {criterion}")
    print(f"Optimizer:\n {optimizer}")
    

if __name__ == "__main__":
    main()
