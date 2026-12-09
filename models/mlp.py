import torch
import torch.nn as nn

def create_mlp_model(learning_rate=0.001) -> tuple[nn.Module, nn.Module, torch.optim.Optimizer]:
    """
    Creates a simple MLP model for time series forecasting.
    
    args:
        learning_rate (float): The learning rate for the optimizer.
        
    returns:
        model (nn.Module): The MLP model.
        criterion (nn.Module): The loss function.
        optimizer (torch.optim.Optimizer): The optimizer for training.
    """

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
    "For testing purposes"

    model, criterion, optimizer = create_mlp_model()
    
    print(model)
    print(criterion)
    print(optimizer)
    

if __name__ == "__main__":
    main()
