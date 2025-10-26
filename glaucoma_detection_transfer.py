import os
import argparse
from PIL import Image
import torch
from torchvision import transforms
import numpy as np
from model import GlaucomaNetTransfer  # Transfer learning model
from grad_cam import GradCAM, show_cam_on_image

# --------------------------
# Argument parser
# --------------------------
parser = argparse.ArgumentParser(description="Glaucoma Detection CLI (Transfer Learning)")
parser.add_argument("--image_folder", type=str, required=True,
                    help="Path to folder containing fundus images")
parser.add_argument("--output_folder", type=str, default="results_transfer",
                    help="Folder to save Grad-CAM heatmaps")
parser.add_argument("--gradcam", action="store_true",
                    help="Generate Grad-CAM heatmaps")
args = parser.parse_args()

# --------------------------
# Device & model
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GlaucomaNetTransfer().to(device)
model.load_state_dict(torch.load("checkpoints/best_model_transfer.pth", map_location=device))
model.eval()

# --------------------------
# Image preprocessing
# --------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),  # Adjust if backbone requires different input size
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

os.makedirs(args.output_folder, exist_ok=True)

# --------------------------
# Prediction loop
# --------------------------
for img_name in os.listdir(args.image_folder):
    if not img_name.lower().endswith((".png",".jpg",".jpeg")):
        continue
    img_path = os.path.join(args.image_folder, img_name)
    image = Image.open(img_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        pred = torch.argmax(outputs, 1).item()
    label_str = "Glaucoma" if pred==1 else "Normal"
    print(f"{img_name}: {label_str}")

    # Grad-CAM
    if args.gradcam:
        cam = GradCAM(model=model, target_layer=model.backbone.features[-1], use_cuda=torch.cuda.is_available())
        grayscale_cam = cam(input_tensor=input_tensor)[0]
        rgb_image = np.array(image.resize((224,224)))/255.0
        cam_image = show_cam_on_image(rgb_image, grayscale_cam)
        save_path = os.path.join(args.output_folder, f"gradcam_{img_name}")
        Image.fromarray(cam_image).save(save_path)
        print(f"Saved Grad-CAM to {save_path}")
