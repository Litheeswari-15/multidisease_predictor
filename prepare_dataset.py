import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

IMAGE_DIR = "HAM10000_images"
CSV_PATH = "HAM10000_metadata.csv"
OUTPUT_DIR = "dataset"

df = pd.read_csv(CSV_PATH)

df = df[["image_id", "dx"]]

train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["dx"])

# Create folders
for split in ["train", "test"]:
    for label in df["dx"].unique():
        os.makedirs(os.path.join(OUTPUT_DIR, split, label), exist_ok=True)

# Move images
def move(data, split):
    for _, row in data.iterrows():
        img = row["image_id"] + ".jpg"
        label = row["dx"]

        src = os.path.join(IMAGE_DIR, img)
        dst = os.path.join(OUTPUT_DIR, split, label, img)

        if os.path.exists(src):
            shutil.copy(src, dst)

move(train_df, "train")
move(test_df, "test")

print("✅ Dataset Ready!")