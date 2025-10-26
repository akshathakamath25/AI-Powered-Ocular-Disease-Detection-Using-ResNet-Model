import os
import torch
from prepare_dataset import collect_images, split_dataset, save_csv
from dataloader import get_loaders
from preprocess import get_transforms
from model import get_model
import torch.nn as nn
import torch.optim as optim

# ----------------- Settings -----------------
dataset_dir = "./dataset/drishtiGS"
model_type = "resnet"  # "cnn" or "resnet"
batch_size = 16
lr = 1e-4
epochs = 10
model_save_path = f"output/models/glaucoma_{model_type}.pth"
train_csv = "train_labels.csv"
test_csv = "test_labels.csv"

# ----------------- Step 1: Prepare dataset -----------------
print("Preparing dataset...")
images = collect_images(dataset_dir)
if not images:
    raise ValueError("No labeled images found! Check your folder structure.")
train_set, test_set = split_dataset(images)
save_csv(train_set, train_csv)
save_csv(test_set, test_csv)
print(f"Train images: {len(train_set)}, Test images: {len(test_set)}")
print("CSV files created.")

# ----------------- Step 2: Data Loaders -----------------
print("Loading data...")
train_transform, test_transform = get_transforms()
train_loader, test_loader = get_loaders(
    train_csv=train_csv,
    test_csv=test_csv,
    batch_size=batch_size,
    train_transform=train_transform,
    test_transform=test_transform
)

# ----------------- Step 3: Model, Loss, Optimizer -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model(model_type=model_type).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# ----------------- Step 4: Training -----------------
print(f"Training {model_type.upper()}...")
for epoch in range(epochs):
    model.train()
    running_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

# ----------------- Step 5: Save Model -----------------
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
torch.save(model.state_dict(), model_save_path)
print(f"{model_type.upper()} model saved at {model_save_path}")

# ----------------- Step 6: Evaluation -----------------
print("Evaluating on test set...")
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"{model_type.upper()} Accuracy: {100*correct/total:.2f}%")
