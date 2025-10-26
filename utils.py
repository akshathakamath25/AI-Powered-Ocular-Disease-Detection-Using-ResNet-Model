import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Allowed image extensions
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}


def find_images_recursive(root_dir):
    """
    Recursively find all image files in a directory and its subdirectories.
    Returns a sorted list of image file paths.
    """
    paths = []
    for root, _, files in os.walk(root_dir):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTS:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def create_label_csv_from_folder(root_dir, out_csv='labels.csv', positive_folder_names=None):
    """
    Create a labels CSV file automatically when dataset folders are structured like:
      root_dir/
        ├── glaucoma/
        └── normal/
    
    Args:
        root_dir (str): Path to the dataset folder
        out_csv (str): Output CSV path
        positive_folder_names (list): List of folder names to be labeled as positive (glaucoma)
    
    Returns:
        pd.DataFrame: DataFrame containing 'image_path' and 'label'
    """
    rows = []
    if positive_folder_names is None:
        positive_folder_names = ['glaucoma', 'Glaucoma', 'G']

    for root, _, files in os.walk(root_dir):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTS:
                full_path = os.path.join(root, f)
                label = 1 if any(p.lower() in root.lower() for p in positive_folder_names) else 0
                rows.append({'image_path': full_path, 'label': label})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"✅ Label CSV created and saved to: {out_csv} (Total images: {len(df)})")
    return df


def load_labels_csv(csv_path):
    """
    Load a CSV file containing 'image_path' and 'label' columns.
    """
    df = pd.read_csv(csv_path)
    if 'image_path' not in df.columns:
        # Allow for alternative column names like 'filename'
        if 'filename' in df.columns:
            df = df.rename(columns={'filename': 'image_path'})
    return df


def train_val_split(df, test_size=0.2, random_state=42, stratify_col='label'):
    """
    Split the dataset DataFrame into train and validation sets.
    Uses stratified sampling to balance classes.
    """
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[stratify_col]
    )

    print(f"🧠 Train samples: {len(train_df)}, Validation samples: {len(val_df)}")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
