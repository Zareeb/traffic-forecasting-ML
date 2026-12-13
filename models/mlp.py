import torch
import torch.nn as nn


def create_mlp_model(
    # Default parameters corresponding to FEAT-04
    learning_rate = 0.001, 
    input_dim = 12, 
    weight_decay = 1e-3
    ):
    """Create the MLP, loss function, and optimizer used for forecasting.

    Args:
        learning_rate (float): Adam optimizer learning rate.
        input_dim (int): Number of input features per valid sample.

    Returns:
        tuple[torch.nn.Module, torch.nn.Module, torch.optim.Optimizer]:
            The MLP, mean-squared-error loss, and Adam optimizer.
    """
    model = nn.Sequential(
        nn.Linear(input_dim, 256),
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
        weight_decay = weight_decay
    )

    return model, criterion, optimizer

def main():
    # For testing purposes
    print(f"Testing MLP model creation...")

    model, criterion, optimizer = create_mlp_model()
    
    print(f"Model:\n {model}")
    print(f"Criterion:\n {criterion}")
    print(f"Optimizer:\n {optimizer}")
    

if __name__ == "__main__":
    main()
