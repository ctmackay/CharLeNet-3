import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split

from src.datasets.ava_dataset import AVADataset
from src.models.aesthetic_model import AestheticModel

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, scores in tqdm(dataloader, desc="Training"):
        images, scores = images.to(device), scores.to(device).view(-1, 1)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, scores)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(dataloader.dataset)

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, scores in tqdm(dataloader, desc="Evaluating"):
            images, scores = images.to(device), scores.to(device).view(-1, 1)
            outputs = model(images)
            loss = criterion(outputs, scores)

            running_loss += loss.item() * images.size(0)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(scores.cpu().numpy())

    avg_loss = running_loss / len(dataloader.dataset)
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)

    # Calculate MAE as an extra metric
    mae = np.mean(np.abs(all_preds - all_targets))

    return avg_loss, mae

def main():
    # Hyperparameters
    AVA_TXT = "/home/charles/code/AVA_dataset_full/AVA.txt"
    IMAGES_DIR = "/home/charles/code/AVA_dataset_full/images/"
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    EPOCHS = 10
    CHECKPOINT_DIR = "checkpoints"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Dataset & Split
    # Note: In a real scenario, we'd use a fixed seed for reproducibility
    full_dataset = AVADataset(AVA_TXT, IMAGES_DIR, transform=transform)

    # For demonstration/testing, we use a subset because the full dataset is huge
    # and we don't have the images extracted yet.
    indices = np.arange(len(full_dataset))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Model, Loss, Optimizer
    model = AestheticModel(backbone_name='resnet50', pretrained=False).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARMENT_RATE)

    print(f"Starting training on {DEVICE}...")
    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_mae = validate(model, val_loader, criterion, DEVICE)

        print(f"Epoch [{epoch+1}/{EPOCHS}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.4f}")

        # Save checkpoint
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

if __name__ == "__main__":
    # Small fix for the import error I noticed in my draft
    # Replacing AVADatast with AVADataset
    try:
        main()
    except Exception as e:
        print(f"Training failed: {e}")
