import pandas as pd
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
import os

print(os.listdir("E:/MY_PROJECT/dataset"))
print(os.listdir("E:/MY_PROJECT/dataset/train_images"))
# =========================
# CONFIG
# =========================
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
DATA_DIR = "E:/MY_PROJECT/dataset/train_images/train_images"
CSV_PATH = "E:/MY_PROJECT/dataset/train.csv"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(CSV_PATH)

# =========================
# PREPROCESS FUNCTION
# =========================
def load_image(image_id):
    import os

    possible_ext = [".png", ".jpg", ".jpeg"]

    for ext in possible_ext:
        path = os.path.join(DATA_DIR, image_id + ext)

        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0
                return img

    print("❌ Missing:", image_id)
    return None
# =========================
# CREATE DATASET
# =========================
images = []
labels_dr = []
labels_heart = []
labels_hyper = []

for idx, row in df.iterrows():
    img = load_image(row['id_code'])

    if img is None:
        continue

    images.append(img)

    dr = row['diagnosis']
    labels_dr.append(dr)

    heart = 1 if dr >= 2 else 0
    hyper = 1 if dr >= 3 else 0

    labels_heart.append(heart)
    labels_hyper.append(hyper)

images = np.array(images)
labels_dr = np.array(labels_dr)
labels_heart = np.array(labels_heart)
labels_hyper = np.array(labels_hyper)
print("Images:", len(images))
print("DR:", len(labels_dr))
print("Heart:", len(labels_heart))
print("Hyper:", len(labels_hyper))

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_val, y_dr_train, y_dr_val, y_h_train, y_h_val, y_hp_train, y_hp_val = train_test_split(
    images, labels_dr, labels_heart, labels_hyper,
    test_size=0.2, random_state=42
)

# =========================
# MODEL (TRANSFER LEARNING)
# =========================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)

# 🔥 3 Outputs
dr_output = layers.Dense(5, activation='softmax', name='dr_output')(x)
heart_output = layers.Dense(1, activation='sigmoid', name='heart_output')(x)
hyper_output = layers.Dense(1, activation='sigmoid', name='hyper_output')(x)

model = models.Model(inputs=base_model.input,
                     outputs=[dr_output, heart_output, hyper_output])

# =========================
# COMPILE
# =========================
model.compile(
    optimizer='adam',
    loss={
        'dr_output': 'sparse_categorical_crossentropy',
        'heart_output': 'binary_crossentropy',
        'hyper_output': 'binary_crossentropy'
    },
    metrics={
        'dr_output': 'accuracy',
        'heart_output': 'accuracy',
        'hyper_output': 'accuracy'
    }
)

model.summary()

# =========================
# TRAIN
# =========================
history = model.fit(
    X_train,
    {
        'dr_output': y_dr_train,
        'heart_output': y_h_train,
        'hyper_output': y_hp_train
    },
    validation_data=(
        X_val,
        {
            'dr_output': y_dr_val,
            'heart_output': y_h_val,
            'hyper_output': y_hp_val
        }
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# =========================
# SAVE MODEL
# =========================
model.save("model.keras")