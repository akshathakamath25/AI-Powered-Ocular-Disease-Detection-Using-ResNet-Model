# glaucoma_detection.py
# ============================================
# AI-Based Early Detection of Glaucoma
# Improved to reduce false positives on normal fundus images
# ============================================

import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight
import seaborn as sns
import matplotlib.pyplot as plt
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout

# ... (imports remain the same)

# ==========================
# 1️⃣ Load Dataset
# ==========================

def load_dataset(base_dir):
    images, labels = [], []
    for label_dir in os.listdir(base_dir):
        label_path = os.path.join(base_dir, label_dir)
        if not os.path.isdir(label_path):
            continue
        # Improved check: only check the final folder name (label_dir)
        label = 1 if "glaucoma" in label_dir.lower() or "gla" in label_dir.lower() else 0
        
        for img_name in os.listdir(label_path):
            img_path = os.path.join(label_path, img_name)
            try:
                # ... (rest of the logic remains the same)
                img = cv2.imread(img_path)
                img = preprocess_image(img)
                images.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    return np.array(images), np.array(labels)


# ==========================
# 2️⃣ Preprocess Images
# ==========================

def preprocess_image(img):
    if img is None:
        return np.zeros((224, 224, 3), dtype=np.uint8)

    # Resize
    img = cv2.resize(img, (224, 224))

    # Normalize
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0

    # CLAHE (Contrast Enhancement)
    lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return enhanced / 255.0


# ==========================
# 3️⃣ Train / Test Split
# ==========================

dataset_dir = "dataset/drishtiGS/train_test_split"  # ✅ update to your dataset path
X, y = load_dataset(dataset_dir)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"✅ Total images: {len(X)}, Train: {len(X_train)}, Test: {len(X_test)}")


# ==========================
# 4️⃣ Handle Class Imbalance
# ==========================

cw = class_weight.compute_class_weight(
    'balanced', classes=np.unique(y_train), y=y_train
)
class_weights = dict(enumerate(cw))
print(f"Class Weights: {class_weights}")


# ==========================
# 5️⃣ Build Model (EfficientNet)
# ==========================

base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()


# ==========================
# 6️⃣ Train Model
# ==========================

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=16,
    class_weight=class_weights,
    verbose=1
)


# ==========================
# 7️⃣ Evaluate Model
# ==========================

y_pred_prob = model.predict(X_test)
# Adjust threshold to reduce false positives
threshold = 0.6
y_pred = (y_pred_prob > threshold).astype(int)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=["Normal", "Glaucoma"]))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Normal", "Glaucoma"],
            yticklabels=["Normal", "Glaucoma"])
plt.title("Confusion Matrix")
plt.show()


# ==========================
# 8️⃣ Save Model
# ==========================

model.save("glaucoma_detector_optimized.h5")
print("✅ Model saved as glaucoma_detector_optimized.h5")
