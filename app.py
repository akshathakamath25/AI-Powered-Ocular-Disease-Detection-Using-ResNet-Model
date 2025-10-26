from flask import Flask, render_template, request, url_for, jsonify
import torch
import torch.nn.functional as F
import os
from PIL import Image
from torchvision import transforms
import numpy as np
import cv2
import uuid
import sys 

# --- CRITICAL MODEL IMPORT ---
try:
    # 'model.py' must be in the same directory and now outputs 3 classes
    from model import get_model 
except ImportError as e:
    print(f"CRITICAL ERROR: Failed to import model.py. Ensure it exists and has 'get_model'. Error: {e}", file=sys.stderr)
    sys.exit(1)


# --- FLASK APP INITIALIZATION ---
app = Flask(__name__)

# --- GLOBAL CONFIGURATION & CONSTANTS ---
DISEASE_LABELS = ["Glaucoma", "Diabetic Retinopathy (DR)", "Age-related Macular Degeneration (AMD)"]
NUM_DISEASES = len(DISEASE_LABELS)
CONFIDENCE_THRESHOLD = 0.5 
REFERRAL_THRESHOLD = 0.4 
DEFAULT_MODEL = 'resnet'
SUPPORTED_MODELS = ['resnet', 'cnn'] 

# File paths
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UPLOAD_FOLDER = 'static/uploads'
CAM_FOLDER = 'static/cams'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['CAM_FOLDER'] = CAM_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True) 
os.makedirs(CAM_FOLDER, exist_ok=True) 

# --- MODEL LOADING & CACHE ---
MODEL_CACHE = {}

def load_model_from_cache(model_type):
    """Loads model from disk or cache."""
    if model_type not in MODEL_CACHE:
        model_path = os.path.join(os.getcwd(), "output", "models", f"glaucoma_{model_type}.pth") 
        print(f"Attempting to load model weights from: {model_path}")
        
        try:
            model = get_model(model_type=model_type, num_classes=NUM_DISEASES).to(device)
            
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.eval()
                MODEL_CACHE[model_type] = model
                print(f"SUCCESS: Model {model_type} loaded successfully.")
            else:
                print(f"WARNING: Weights for {model_type} not found. Running in DUMMY mode.")
                return None
        except Exception as e:
            print(f"CRITICAL ERROR loading {model_type} model: {e}", file=sys.stderr)
            return None
            
    return MODEL_CACHE.get(model_type)

# --- UNCERTAINTY CALCULATION (MC Dropout) ---
def calculate_uncertainty(model, input_tensor, T=25):
    """
    Calculates predictive mean and entropy for a multi-label model (3 classes).
    """
    model.train() 
    
    predictions = []
    with torch.no_grad():
        for _ in range(T):
            output = model(input_tensor)
            prob = torch.sigmoid(output)
            predictions.append(prob.cpu().numpy())
    
    predictions = np.array(predictions) 
    
    avg_prediction = np.mean(predictions, axis=0)[0] 
    
    # Calculate Predictive Entropy
    avg_confidence_all = np.mean(avg_prediction)
    epsilon = 1e-10 
    entropy = -(avg_confidence_all * np.log(avg_confidence_all + epsilon) + 
                 (1 - avg_confidence_all) * np.log(1 - avg_confidence_all + epsilon))

    model.eval()

    return avg_prediction, entropy


# --- UTILITY FUNCTIONS (Dummy results use 'random' only locally) ---
def generate_dummy_results():
    """Generates random results for DUMMY mode."""
    import random
    
    dummy_results = {}
    present_diseases = []
    
    for disease in DISEASE_LABELS:
        confidence = random.uniform(0.05, 0.95)
        is_detected = confidence >= CONFIDENCE_THRESHOLD
        status = "Detected" if is_detected else "Not Detected"
        
        dummy_results[disease] = {
            "status": status,
            "confidence": f"{confidence * 100:.2f}%"
        }
        if is_detected:
            present_diseases.append(disease)

    avg_confidence_all = np.mean([float(r['confidence'].strip('%')) / 100 for r in dummy_results.values()])
    epsilon = 1e-10
    entropy = -(avg_confidence_all * np.log(avg_confidence_all + epsilon) + 
                 (1 - avg_confidence_all) * np.log(1 - avg_confidence_all + epsilon))
    
    referral_status = "REQUIRES EXPERT REVIEW" if entropy > REFERRAL_THRESHOLD else None

    if len(present_diseases) > 1:
        comorbidity_profile = f"HIGH COMORBIDITY RISK: Detected {len(present_diseases)} conditions ({', '.join(present_diseases)}). Urgent follow-up recommended."
    elif len(present_diseases) == 1:
        comorbidity_profile = f"Single detection: {present_diseases[0]}. Routine follow-up."
    else:
        comorbidity_profile = "No significant disease findings."
        
    return dummy_results, f"{entropy:.3f}", referral_status, comorbidity_profile

# Transformation pipeline
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- Grad-CAM Placeholder Functions ---
def generate_gradcam_pytorch(model, original_image, input_tensor):
    print("Grad-CAM generation running (Placeholder)")
    # Placeholder: Return a small white image array and a dummy class index
    return np.ones(original_image.size[::-1]) * 255, 0 

def overlay_heatmap(image, heatmap, alpha=0.4):
    print("Overlaying heatmap (Placeholder)")
    # Placeholder: Just return the original image copy
    return image.copy() 

# --- ROUTES ---

# 1. Home Page (Root /)
@app.route("/", methods=['GET'])
def home_page():
    """Renders the main Home/Landing page (using home.html)."""
    return render_template("home.html")


# 2. Prediction Tool GET Page (The image upload form)
@app.route("/predict_tool", methods=['GET'])
def predict_tool_page():
    """Renders the prediction tool page (using prediction_tool.html)."""
    return render_template("prediction_tool.html", image_url=None, cam_url=None, model_type=DEFAULT_MODEL, 
                           uncertainty=None, REFERRAL_THRESHOLD=REFERRAL_THRESHOLD)


# 3. Prediction POST Route (Handles the form submission)
@app.route("/predict", methods=["POST"])
def predict():
    """Handles image upload, runs multi-label prediction, and displays the result."""
    
    model_type = request.form.get('model_select', DEFAULT_MODEL)
    if model_type not in SUPPORTED_MODELS:
        model_type = DEFAULT_MODEL
        
    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template("prediction_tool.html", error_message="No image selected.", model_type=model_type)

    file = request.files['file']
    
    # --- File Handling ---
    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_filename = str(uuid.uuid4()) + '.' + ext
    uploaded_image_fs_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    
    try:
        file.save(uploaded_image_fs_path)
        image_url = url_for('static', filename=f'uploads/{unique_filename}')
        original_image = Image.open(uploaded_image_fs_path).convert("RGB")
        
        # --- Model Loading and DUMMY Fallback Check ---
        model = load_model_from_cache(model_type)
        if model is None:
            # Fallback to dummy mode
            dummy_results, uncertainty_score, referral_status, comorbidity_profile = generate_dummy_results()
            return render_template("prediction_tool.html", 
                                   disease_results=dummy_results, 
                                   warning="Running in DUMMY mode (Model weights not found).", 
                                   image_url=image_url, 
                                   model_type=model_type,
                                   comorbidity_profile=comorbidity_profile,
                                   uncertainty=uncertainty_score,
                                   referral_status=referral_status,
                                   REFERRAL_THRESHOLD=REFERRAL_THRESHOLD)

        # --- Actual Prediction Logic ---
        input_tensor = transform(original_image).unsqueeze(0).to(device)
        avg_prob, entropy_score = calculate_uncertainty(model, input_tensor, T=25)
        
        disease_results = {}
        present_diseases = []

        # Process Results and Comorbidity Check
        for i, disease in enumerate(DISEASE_LABELS):
            confidence = avg_prob[i]
            is_detected = confidence >= CONFIDENCE_THRESHOLD
            
            status = "Detected" if is_detected else "Not Detected"
            
            disease_results[disease] = {
                "status": status,
                "confidence": f"{confidence * 100:.2f}%"
            }
            if is_detected:
                present_diseases.append(disease)

        # Referral/Reject Threshold
        referral_status = None
        if entropy_score > REFERRAL_THRESHOLD:
            referral_status = "REQUIRES EXPERT REVIEW"

        # Comorbidity Risk Profile Generation
        if len(present_diseases) > 1:
            comorbidity_profile = f"HIGH COMORBIDITY RISK: Detected {len(present_diseases)} conditions ({', '.join(present_diseases)}). Urgent follow-up recommended."
        elif len(present_diseases) == 1:
            comorbidity_profile = f"Single detection: {present_diseases[0]}. Routine follow-up."
        else:
            comorbidity_profile = "No significant disease findings."
        
        # Grad-CAM Generation
        heatmap, target_class = generate_gradcam_pytorch(model, original_image, input_tensor)
        final_cam_image = overlay_heatmap(original_image, heatmap)
        
        cam_filename = f"cam_{unique_filename}"
        cam_image_fs_path = os.path.join(app.config['CAM_FOLDER'], cam_filename)
        final_cam_image.save(cam_image_fs_path)
        cam_url = url_for('static', filename=f'cams/{cam_filename}')

        # Render Results
        return render_template("prediction_tool.html", 
                               disease_results=disease_results, 
                               comorbidity_profile=comorbidity_profile,
                               uncertainty=f"{entropy_score:.3f}",
                               referral_status=referral_status,
                               image_url=image_url,
                               cam_url=cam_url,
                               model_type=model_type,
                               REFERRAL_THRESHOLD=REFERRAL_THRESHOLD)
    
    except Exception as e:
        print(f"Prediction processing error: {e}", file=sys.stderr)
        img_url = locals().get('image_url', None)
        return render_template("prediction_tool.html", error_message=f"An unexpected prediction error occurred: {e}", 
                               image_url=img_url, model_type=model_type, REFERRAL_THRESHOLD=REFERRAL_THRESHOLD)


# --- DISEASE INFO ROUTES (Placeholders for navigation) ---

@app.route("/glaucoma_info", methods=['GET'])
def glaucoma_info():
    """Renders the Glaucoma info page."""
    # Assuming you have a generic template for disease info, or specific ones
    return render_template("disease_info.html", disease="Glaucoma", title="Glaucoma Information") 

@app.route("/dr_info", methods=['GET'])
def dr_info():
    """Renders the Diabetic Retinopathy info page."""
    return render_template("disease_info.html", disease="Diabetic Retinopathy (DR)", title="Diabetic Retinopathy Information")

@app.route("/amd_info", methods=['GET'])
def amd_info():
    """Renders the AMD info page."""
    return render_template("disease_info.html", disease="Age-related Macular Degeneration (AMD)", title="AMD Information")

# --- RUN BLOCK ---
if __name__ == "__main__":
    print("Attempting to pre-load models...")
    for model_name in SUPPORTED_MODELS:
        load_model_from_cache(model_name)
    
    app.run(debug=True)
