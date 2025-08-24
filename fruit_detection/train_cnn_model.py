import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.utils import to_categorical

# Paths
image_folder = "D:/fruit_ml/fruit_detection/converted/all_images"
csv_path = "D:/fruit_ml/fruit_detection/dataset/fruit_info.csv"
model_path = "D:/fruit_ml/fruit_detection/ml_model/fruit_model.keras"
label_path = "D:/fruit_ml/fruit_detection/ml_model/label_classes.npy"
img_size = 100

# Load image data
data = pd.read_csv(csv_path)
X, y = [], []

for _, row in data.iterrows():
    img_path = os.path.join(image_folder, row["Image"])
    if os.path.exists(img_path):
        img = cv2.imread(img_path)
        img = cv2.resize(img, (img_size, img_size))
        X.append(img)
        y.append(row["Fruit"])

# Preprocessing
X = np.array(X) / 255.0
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_encoded = to_categorical(y_encoded)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(y_encoded.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# Save model and labels
model.save(model_path)  # ✅ Saves as .keras file
np.save(label_path, le.classes_)

