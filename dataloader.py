import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

class GlaucomaDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        """
        csv_file: path to train_labels.csv or test_labels.csv
        transform: torchvision transforms for preprocessing/augmentation
        """
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data.iloc[idx, 0]
        label = int(self.data.iloc[idx, 1])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

def get_loaders(train_csv, test_csv=None, batch_size=16, train_transform=None, test_transform=None):
    """
    Returns train_loader and optionally test_loader
    """
    train_dataset = GlaucomaDataset(train_csv, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    test_loader = None
    if test_csv is not None:
        test_dataset = GlaucomaDataset(test_csv, transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
