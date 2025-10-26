import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# Define the number of diseases to classify: Glaucoma, DR, AMD
NUM_DISEASES = 3

# --- Small CNN version (Updated for Multi-Label and MC Dropout) ---
class GlaucomaCNN(nn.Module):
    def __init__(self):
        super(GlaucomaCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(64*26*26, 128)
        self.dropout = nn.Dropout(p=0.5)  # Dropout layer for MC Dropout
        self.fc2 = nn.Linear(128, NUM_DISEASES) # Output size changed to 3

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x,2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x,2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x,2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# --- Pretrained ResNet50 version (Updated for Multi-Label and MC Dropout) ---
class GlaucomaResNet(nn.Module):
    def __init__(self, num_classes=NUM_DISEASES, pretrained=True):
        super(GlaucomaResNet, self).__init__()
        self.model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        # 1. Remove the original final FC layer
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Identity()
        
        # 2. Add Dropout and a new Classifier head
        self.dropout = nn.Dropout(p=0.5)
        self.classifier = nn.Linear(num_ftrs, num_classes) # Output size changed to 3

    def forward(self, x):
        x = self.model(x)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

# --- Factory function to choose model ---
def get_model(model_type="resnet"):
    if model_type.lower() == "cnn":
        return GlaucomaCNN()
    elif model_type.lower() == "resnet":
        return GlaucomaResNet()
    else:
        raise ValueError("Invalid model_type. Choose 'cnn' or 'resnet'.")