import torch
import torch.nn as nn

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
    model, criterion, optimizer = create_mlp_model(lr)
    
    print(model)
    print(criterion)
    print(optimizer)
    

if __name__ == "__main__":
    main()
