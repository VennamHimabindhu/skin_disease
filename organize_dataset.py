import pandas as pd
import shutil
import os

# Read metadata CSV
metadata = pd.read_csv("dataset_raw/HAM10000_metadata.csv")

# Where images are currently stored
image_folder = "dataset_raw/HAM10000_images"

# Where we want sorted dataset to go
output_folder = "dataset"

# Map dataset labels to readable folder names
label_map = {
    "nv": "melanocytic_nevi",
    "mel": "melanoma",
    "bkl": "benign_keratosis",
    "bcc": "basal_cell_carcinoma",
    "akiec": "actinic_keratoses",
    "vasc": "vascular_lesions",
    "df": "dermatofibroma"
}

# Create folders if not already created
for folder in label_map.values():
    os.makedirs(os.path.join(output_folder, folder), exist_ok=True)

# Move images into correct class folders
for _, row in metadata.iterrows():
    img_name = row["image_id"] + ".jpg"
    src = os.path.join(image_folder, img_name)
    dst = os.path.join(output_folder, label_map[row["dx"]], img_name)

    if os.path.exists(src):
        shutil.copy(src, dst)

print("✅ Dataset sorted successfully!")
