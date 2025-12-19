#!/usr/bin/env python3

"""
Main entry point for the MNIST training and testing pipeline.
This script parses command-line arguments, loads the dataset, sets up the computation device (CPU or CUDA),
and dispatches to either the training or testing routine based on the provided mode.
Modules:
    - torch: PyTorch library for tensor computations and deep learning.
    - test: Module containing the testing routine.
    - utils.paser.get_args: Function to parse command-line arguments.
    - utils.loadData.load_data: Function to load training and testing data.
Execution Flow:
    1. Parse command-line arguments.
    2. Load training and testing data from the specified directory.
    3. Determine computation device (CUDA if available and not disabled).
    4. If mode is 'train', import and invoke the training routine.
    5. Otherwise, import and invoke the testing routine.
Arguments:
    args (Namespace): Parsed command-line arguments.
        - data_dir (str): Directory containing the dataset.
        - no_cuda (bool): Flag to disable CUDA.
        - mode (str): Operation mode, either 'train' or 'test'.
Note:
    The script expects the presence of 'train' and 'test' modules with corresponding functions.
"""
import torch
import test
from utils.paser import get_args
from utils.loadData import load_data


if __name__ == "__main__":
    args = get_args()

    train_data, test_data = load_data(args.data_dir)

    if not args.no_cuda and torch.cuda.is_available():
        print("Using CUDA for computation.")
        device = torch.device("cuda")

    if args.mode == "train":
        from train import train

        train(args=args, train_data=train_data, device=device)
    else:
        from test import test

        test(args=args, test_data=test_data, device=device)
