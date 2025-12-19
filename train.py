
from multiprocessing import process
from turtle import backward
from scipy import optimize
import torch
from utils.paser import get_args

def train(args,train_data,device):
    """
    Trains a MNIST model using the provided training data and arguments.
    Args:
        args: An object containing training configuration parameters. Expected attributes include:
            - batch_size (int): Number of samples per batch.
            - epochs (int): Number of training epochs.
            - lr (float): Learning rate for the optimizer.
            - momentum (float): Momentum factor (not used in optimizer here).
            - data_dir (str): Directory containing the data (not used in this function).
            - save_model_path (str): Path to save the trained model.
            - log_interval (int): Interval (in batches) for logging training progress.
        train_data: The training dataset, compatible with PyTorch DataLoader.
        device: The device (e.g., 'cpu' or 'cuda') on which to train the model.
    Side Effects:
        - Prints training configuration and progress to stdout.
        - Saves the trained model's state dictionary to the specified path.
    Note:
        The 'momentum' and 'data_dir' arguments are accessed but not used in the training process.
    """
    print(f"\
            ================= Training the Minist Model =================\n \
            Batch Size: {args.batch_size}\n \
            Epochs: {args.epochs}\n \
            Learning Rate: {args.lr}\n \
            Momentum: {args.momentum}\n \
            Data Directory: {args.data_dir}\n \
            Save Model Path: {args.save_model_path}\n \
            ------------------------------------------------------------\n \
        ")
    
    batch_size = args.batch_size
    epochs = args.epochs
    lr = args.lr
    momentum = args.momentum
    data_dir = args.data_dir
    save_model_path = args.save_model_path

    train_loader=torch.utils.data.DataLoader(dataset=train_data,batch_size=batch_size,shuffle=True,num_workers=4)

    from model import Mnist     
    model=Mnist().to(device)

    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    loss_fn=torch.nn.CrossEntropyLoss()

    model.train()
    for epoch_idx in range(epochs):
        for batch_idx,(data,traget) in enumerate(train_loader):
            data,data_target=data.to(device),traget.to(device)

            model(data)
            output=model(data)

            loss=loss_fn(output,data_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_idx % args.log_interval == 0:
                print(f'Train Epoch: {epoch_idx} [{batch_idx * len(data)}/{len(train_loader.dataset)} ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
    torch.save(model.state_dict(),save_model_path)
    print(f"Model saved to {save_model_path}")






