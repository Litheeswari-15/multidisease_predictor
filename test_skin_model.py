import tensorflow as tf
import numpy as np
import cv2

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model("skin_model.keras")

# ---------------- CLASS LABELS ----------------
classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# ---------------- LOAD IMAGE ----------------
img_path = "test.jpg"   # 👉 put any test image here

img = cv2.imread(img_path)
img = cv2.resize(img, (224, 224))
img = img / 255.0
img = np.reshape(img, (1, 224, 224, 3))

# ---------------- PREDICT ----------------
pred = model.predict(img)
class_index = np.argmax(pred)

print("Prediction:", classes[class_index])



