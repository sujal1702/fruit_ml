import numpy as np
import cv2
from keras.models import load_model
import os

# Load your trained CNN model
model = load_model("ml_model/fruit_model.keras")

  # or "fruit_model.keras" if saved that way

# List of your fruit classes (in the same order as used during training)
labels = ['Apple', 'Banana', 'Grapes', 'Mango', 'Orange', 'Papaya', 'Pineapple']

# Set image path to test (you can replace this with any image path from your dataset)
img_path = "converted/all_images/a1.jpg"  # Change to the actual image file name you want to test

# Load and preprocess the image
img_size = 100
img = cv2.imread(img_path)
img = cv2.resize(img, (img_size, img_size))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)

# Predict
prediction = model.predict(img)
class_index = np.argmax(prediction)
confidence = np.max(prediction)

print("Predicted Fruit:", labels[class_index])
print("Confidence:", round(confidence * 100, 2), "%")
