import torch
import torchvision


def load_data(data_path):
    """
    Loads the MNIST dataset from the specified directory.
    Args:
        data_path (str): The path to the directory containing the MNIST data.
    Returns:
        tuple: A tuple (train_data, test_data) where each is a torchvision.datasets.MNIST object,
               or None if loading fails.
    Raises:
        Prints an error message and returns None if an exception occurs during loading.
    """
    try:
        transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

        train_data = torchvision.datasets.MNIST(
            root=data_path, train=True, transform=transform, download=False
        )

        test_data = torchvision.datasets.MNIST(
            root=data_path, train=False, transform=transform, download=False
        )
        return train_data, test_data
    except Exception as e:
        print(f"Error loading data from {data_path}: {e}")
        return None
