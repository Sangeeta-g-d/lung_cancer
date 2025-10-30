import numpy as np
from django.shortcuts import render
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# Load model once
model = load_model('ml_model/lung_model.h5')

# Class labels (adjust based on your dataset folder names)
class_labels = ['benign', 'malignant', 'normal']

def index(request):
    result = None
    probability = None

    if request.method == 'POST' and 'image' in request.FILES:
        img_file = request.FILES['image']

        # Save uploaded image temporarily
        img_path = 'temp_image.jpg'
        with open(img_path, 'wb+') as f:
            for chunk in img_file.chunks():
                f.write(chunk)

        # Preprocess image
        img = image.load_img(img_path, target_size=(150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        # Predict
        prediction = model.predict(img_array)
        predicted_class = class_labels[np.argmax(prediction)]
        confidence = round(np.max(prediction) * 100, 2)

        result = predicted_class.capitalize()
        probability = confidence

        # Optionally delete the temp image
        os.remove(img_path)

    return render(request, 'index.html', {
        'result': result,
        'probability': probability
    })
