import os
import cv2
import numpy as np
import pandas as pd
from django.shortcuts import render
from django.conf import settings
from django.core.files.storage import FileSystemStorage
import joblib

# Load model and encoder
model_path = os.path.join(settings.BASE_DIR, 'ml_model/fruit_model.pkl')
encoder_path = os.path.join(settings.BASE_DIR, 'ml_model/label_encoder.pkl')
csv_path = os.path.join(settings.BASE_DIR, 'dataset/fruit_info.csv')

model = joblib.load(model_path)
label_encoder = joblib.load(encoder_path)
fruit_data = pd.read_csv(csv_path)

def home(request):
    return render(request, 'home.html')

def predict_result(request):
    if request.method == 'POST' and request.FILES.get('image'):
        image_file = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(image_file.name, image_file)
        file_url = fs.url(filename)
        image_path = os.path.join(settings.MEDIA_ROOT, filename)

        # Preprocess image
        image = cv2.imread(image_path)
        if image is None:
            return render(request, 'predict.html', {
                'error': 'Invalid image input. Please upload a valid fruit image.'
            })

        image = cv2.resize(image, (100, 100))
        image = image.flatten().reshape(1, -1) / 255.0

        # Predict probabilities
        probs = model.predict_proba(image)
        max_prob = np.max(probs)
        predicted_label = model.predict(image)[0]
        predicted_fruit = label_encoder.inverse_transform([predicted_label])[0]

        # Confidence threshold
        if max_prob < 0.7:
            return render(request, 'predict.html', {
                'error': 'This does not appear to be a fruit image. Please upload a valid fruit photo.'
            })

        fruit_info = fruit_data[fruit_data['Fruit'] == predicted_fruit].iloc[0]
        return render(request, 'predict.html', {
            'fruit_name': predicted_fruit,
            'bio_name': fruit_info['Biological Name'],
            'benefits': fruit_info['Benefits'],
            'image_url': file_url
        })

    return render(request, 'home.html')
