import torch
from dataloader import get_loaders
from preprocess import get_transforms
from model import get_model

# ----------------- Settings -----------------
batch_size = 16
model_type = "resnet"  # must match the trained model
train_csv = "train_labels.csv"
test_csv = "test_labels.csv"
model_path = f"output/models/glaucoma_{model_type}.pth"

# ----------------- Device -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------- Data -----------------
_, test_transform = get_transforms()

# Unpack both loaders; we only use test_loader here
_, test_loader = get_loaders(
    train_csv=train_csv,       # required by function, even if not used here
    test_csv=test_csv,
    batch_size=batch_size,
    train_transform=None,
    test_transform=test_transform
)

# ----------------- Load Model -----------------
model = get_model(model_type=model_type).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ----------------- Evaluation -----------------
correct = 0
total = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"{model_type.upper()} Accuracy: {100 * correct / total:.2f}%")
