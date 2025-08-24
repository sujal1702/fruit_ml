import os
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# Paths
image_folder = "D:/fruit_ml/fruit_detection/converted/all_images"
csv_path = "D:/fruit_ml/fruit_detection/fruit_info.csv"
model_save_path = "D:/fruit_ml/fruit_detection/ml_model/fruit_model.pkl"
encoder_save_path = "D:/fruit_ml/fruit_detection/ml_model/fruit_encoder.pkl"

# Load fruit info
df = pd.read_csv(csv_path)

# Extract features and labels
X = []
y = []

for index, row in df.iterrows():
    img_path = os.path.join(image_folder, row['Image'])
    if os.path.exists(img_path):
        img = cv2.imread(img_path)
        img = cv2.resize(img, (100, 100))
        img_flat = img.flatten() / 255.0  # Normalize
        X.append(img_flat)
        y.append(row['Fruit'])  # Use fruit name as label

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model and label encoder
# Save model and encoder
joblib.dump(model, 'D:/fruit_ml/fruit_detection/ml_model/fruit_model.pkl')
joblib.dump(label_encoder, 'D:/fruit_ml/fruit_detection/ml_model/fruit_encoder.pkl')


print("Training complete. Model and encoder saved.")
