from tensorflow.keras.models import load_model
import numpy as np
from tensorflow.keras.preprocessing import image

# Load the pre-trained model
model = load_model('lung_cancer_model_vgg16.h5')

def predict_lung_cancer(img_path):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0  # Rescale the image

    # Get the model prediction
    prediction = model.predict(img_array)
    
    # Return result based on prediction
    if prediction[0] > 0.5:
        return "Cancerous", prediction[0]
    else:
        return "Non-Cancerous", 1 - prediction[0]
