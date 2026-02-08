import os
import time
import torch
import torch.nn as nn
import timm
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.amp import GradScaler, autocast

# Custom dataset to load preprocessed MNIST data
class PreprocessedMNIST(Dataset):
    def __init__(self, data_list, img_size=32):
        self.data_list = data_list
        self.img_size = img_size

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        image, label = self.data_list[idx]
        # If the image is grayscale (1 channel), replicate to convert to 3 channels.
        if image.size(0) == 1:
            image = image.repeat(3, 1, 1)
        return image, label

def load_data(root_dir="preprocessed_mnist_vit", img_size=32):
    # Load preprocessed datasets (saved as .pt files)
    train_data = torch.load(os.path.join(root_dir, "train.pt"))
    val_data   = torch.load(os.path.join(root_dir, "val.pt"))
    test_data  = torch.load(os.path.join(root_dir, "test.pt"))
    
    train_dataset = PreprocessedMNIST(train_data, img_size=img_size)
    val_dataset   = PreprocessedMNIST(val_data,   img_size=img_size)
    test_dataset  = PreprocessedMNIST(test_data,  img_size=img_size)
    return train_dataset, val_dataset, test_dataset

def evaluate(model, data_loader, device):
    """Evaluate the model on the given data loader and return accuracy."""
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

def train_and_evaluate(identifier="vitbase_bs128_lr0.001_ep20",
                       epochs=50,
                       batch_size=128,
                       learning_rate=0.001,
                       img_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.2f} GB")

    # Load data
    train_dataset, val_dataset, test_dataset = load_data(root_dir="preprocessed_mnist_vit", img_size=img_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Create the ViT-Base model
    # model = timm.create_model(
    #     "vit_base_patch16_224",  # switched from vit_tiny to vit_base
    #     img_size=img_size,
    #     pretrained=False,
    #     num_classes=10
    # )
    
    model = timm.create_model(
        "vit_huge_patch14_224",
        img_size=img_size,
        pretrained=False,
        num_classes=10
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scaler = GradScaler()

    best_val_acc = 0.0

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        total, correct = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast(device_type='cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_dataset)
        epoch_train_acc = 100.0 * correct / total

        # Validate
        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_file = os.path.join(f"models/vit/{identifier}", "best_model.pt")
            os.makedirs(os.path.dirname(best_model_file), exist_ok=True)
            torch.save(model.state_dict(), best_model_file)

        epoch_time = time.time() - start_time
        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Loss: {epoch_loss:.4f} "
              f"Train Acc: {epoch_train_acc:.2f}% "
              f"Val Acc: {val_acc:.2f}% "
              f"Time: {epoch_time:.2f}s")

    # Final test evaluation
    final_test_acc = evaluate(model, test_loader, device)
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")

    # Save final model and accuracy
    output_dir = f"vit_{identifier}"
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))
    with open(os.path.join(output_dir, "accuracy.txt"), "w") as f:
        f.write(f"Final Test Accuracy: {final_test_acc:.2f}%\n")
        f.write(f"Best Validation Accuracy: {best_val_acc:.2f}%\n")
    print(f"Model and accuracy details saved to {output_dir}")

if __name__ == "__main__":
    # Reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    identifier = "vitbase_bs128_lr0.001_ep20"
    train_and_evaluate(
        identifier=identifier,
        epochs=5,
        batch_size=512,
        learning_rate=0.001,
        img_size=32
    )
