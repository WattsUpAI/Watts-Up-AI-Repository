import torch
from torchvision import datasets, transforms
from torch.utils.data import random_split
import os

def preprocess_and_save(root_dir="preprocessed_mnist_simple", seed=42):
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    
    # Define a simple transformation pipeline:
    # Convert to tensor and normalize using standard MNIST mean and std.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download MNIST training and test sets with the transform applied
    full_train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    
    # Create a train/validation split from the training set (80% train, 20% validation)
    train_len = int(0.8 * len(full_train_dataset))
    val_len = len(full_train_dataset) - train_len
    train_subset, val_subset = random_split(full_train_dataset, [train_len, val_len])
    
    # Convert datasets to lists of tuples (image, label)
    def process_dataset(dataset):
        processed_data = []
        for idx in range(len(dataset)):
            processed_data.append(dataset[idx])
        return processed_data

    print("Processing training set...")
    processed_train = process_dataset(train_subset)
    print("Processing validation set...")
    processed_val = process_dataset(val_subset)
    print("Processing test set...")
    processed_test = process_dataset(test_dataset)
    
    # Create directory to save preprocessed data if it does not exist
    os.makedirs(root_dir, exist_ok=True)
    
    # Save the processed datasets as .pt files
    torch.save(processed_train, os.path.join(root_dir, "train.pt"))
    torch.save(processed_val, os.path.join(root_dir, "val.pt"))
    torch.save(processed_test, os.path.join(root_dir, "test.pt"))
    
    print(f"Preprocessed training data saved to {os.path.join(root_dir, 'train.pt')}")
    print(f"Preprocessed validation data saved to {os.path.join(root_dir, 'val.pt')}")
    print(f"Preprocessed test data saved to {os.path.join(root_dir, 'test.pt')}")

if __name__ == "__main__":
    preprocess_and_save()
