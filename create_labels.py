import os
import csv

# Path to your dataset folder
dataset_dir = "./dataset/drishtiGS"

# List of valid image extensions
valid_extensions = [".jpg", ".jpeg", ".png", ".tif"]

# Function to recursively get all image files
def get_all_images(directory):
    image_paths = []
    for root, _, files in os.walk(directory):  # os.walk traverses subfolders
        for file in files:
            if any(file.lower().endswith(ext) for ext in valid_extensions):
                image_paths.append(os.path.join(root, file))
    return image_paths

# Get all images
images = get_all_images(dataset_dir)

if not images:
    raise ValueError(f"No images found in {dataset_dir}!")

# Create CSV labels file
labels_file = "labels.csv"
with open(labels_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "label"])  # header
    for img_path in images:
        # Assign label = 1 for now (you can modify based on your dataset)
        writer.writerow([img_path, 1])

print(f"Found {len(images)} images. Labels saved to {labels_file}.")
