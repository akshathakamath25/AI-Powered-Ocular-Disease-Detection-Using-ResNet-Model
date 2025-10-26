import os
import csv
from glob import glob
import random

def collect_images(root_dir):
    images = []

    # ----- DRISHTI: all subfolders under train/test -----
    # MODIFIED LOGIC: INFER LABEL FROM PATH/SUBFOLDER NAME
    drishti_dir = os.path.join(root_dir, "drishtiGS")
    
    # Use os.walk to check subfolders for class names
    for subdir, _, files in os.walk(drishti_dir):
        # Default to Healthy (0) if no class name is found
        class_label = 0 
        
        # Check subfolder path for keywords to determine label
        path_lower = subdir.lower()
        if "glaucoma" in path_lower or "gla" in path_lower:
            class_label = 1 # Glaucoma
        # Note: If path contains 'healthy'/'normal', it remains 0 (the default)
        
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.join(subdir, file)
                images.append((p, class_label))
    
    # ----- REFUGE: all subfolders under training/validation/test -----
    refuge_dir = os.path.join(root_dir, "refuge")
    # This logic is correct as REFUGE dataset explicitly uses "glaucoma" and "healthy" folders
    for class_name in ["glaucoma", "healthy"]:
        class_label = 1 if class_name == "glaucoma" else 0
        class_paths = glob(os.path.join(refuge_dir, "**", class_name, "*.*"), recursive=True)
        for p in class_paths:
            if p.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append((p, class_label))

    return images

def split_dataset(images, train_ratio=0.8):
    random.shuffle(images)
    split_idx = int(len(images) * train_ratio)
    train_set = images[:split_idx]
    test_set = images[split_idx:]
    return train_set, test_set

def save_csv(data, filename):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label"])
        writer.writerows(data)

if __name__ == "__main__":
    dataset_dir = "./dataset"
    images = collect_images(dataset_dir)

    if not images:
        print("No images found! Check folder names and extensions.")
    else:
        train_set, test_set = split_dataset(images)
        save_csv(train_set, "train_labels.csv")
        save_csv(test_set, "test_labels.csv")
        print(f"Total images: {len(images)} | Train: {len(train_set)} | Test: {len(test_set)}")