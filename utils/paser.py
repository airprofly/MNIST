import argparse

def get_args():
    """Parse command-line arguments for MNIST training.
    Returns:
        argparse.Namespace: Parsed command-line arguments with the following attributes:
            batch_size (int): Input batch size for training (default: 64).
            test_batch_size (int): Input batch size for testing (default: 1000).
            epochs (int): Number of epochs to train (default: 10).
            lr (float): Learning rate (default: 0.01).
            momentum (float): SGD momentum (default: 0.9).
            no_cuda (bool): If True, disables CUDA training (default: False).
            seed (int): Random seed for reproducibility (default: 42).
            log_interval (int): How many batches to wait before logging training status (default: 10).
    """
    parser = argparse.ArgumentParser(description="MNIST Training Script")

    # Model parameters
    parser.add_argument('--batch_size', type=int, default=64, help='Input batch size for training (default: 64)')
    parser.add_argument('--test_batch_size', type=int, default=1000, help='Input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train (default: 10)')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate (default: 0.01)')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='Disables CUDA training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--log_interval', type=int, default=10, help='How many batches to wait before logging training status')
    parser.add_argument('--data_dir',type=str,default='./data',help='Directory for storing input data')
    parser.add_argument('--save_model_path',type=str,default='./mnist_model.pth',help='Path to save the trained model')
    parser.add_argument('--mode',type=str,choices=['train','test'],default='train',help='Mode: train or test the model')

    args = parser.parse_args()
    return args