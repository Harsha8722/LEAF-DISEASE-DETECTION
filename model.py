import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import pandas as pd

# Constants
IMAGE_SIZE = 256
CONFIDENCE_THRESHOLD = 95  # Minimum confidence required

# Class names
class_names = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

# Load the pre-trained model
model = tf.keras.models.load_model("saved_model/Leaf Disease Classification.keras")

def predict():
    """Predict the class of the leaf disease and return the result."""
    try:
        # Load the image dataset
        unk_lf = tf.keras.preprocessing.image_dataset_from_directory(
            "temp",
            image_size=(IMAGE_SIZE, IMAGE_SIZE),
            label_mode=None  # No labels since it's unknown
        )

        # Get the first batch of images
        for image_batch in unk_lf.take(1):
            # Predict the batch
            predictions = model.predict(image_batch)
            
            # Get the predicted class and confidence
            pred_class = class_names[np.argmax(predictions[0])]
            confidence = round(np.max(predictions[0]) * 100, 2)

            # Check if confidence is below the threshold
            if confidence < CONFIDENCE_THRESHOLD:
                pred_class = "Unknown"
            
            return pred_class
    except Exception as e:
        return f"Error: {e}"
