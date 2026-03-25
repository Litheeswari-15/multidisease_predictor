import tensorflow as tf
import cv2
import numpy as np

IMG_SIZE = 224

# Load model
model = tf.keras.models.load_model("model.keras")
def preprocess(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Test image
img_path = "test.png"   # <-- put any retina image here

img = preprocess(img_path)

# Predict
dr, heart, hyper = model.predict(img)

print("DR Stage:", np.argmax(dr))

print("Heart Disease:", "YES" if heart[0][0] > 0.5 else "NO")

print("Hypertension:", "YES" if hyper[0][0] > 0.5 else "NO")
