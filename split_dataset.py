import os
import random
import shutil

# -----------------------------
# SOURCE PATHS
# -----------------------------
IMAGES_DIR = "data/images"
LABELS_DIR = "data/labels_yolo"

# -----------------------------
# DESTINATION PATHS
# -----------------------------
TRAIN_IMG_DIR = "dataset/train/images"
TRAIN_LBL_DIR = "dataset/train/labels"

VAL_IMG_DIR = "dataset/val/images"
VAL_LBL_DIR = "dataset/val/labels"

SPLIT_RATIO = 0.8  # 80% train, 20% validation

# -----------------------------
# CREATE DIRECTORIES
# -----------------------------
for path in [
    TRAIN_IMG_DIR, TRAIN_LBL_DIR,
    VAL_IMG_DIR, VAL_LBL_DIR
]:
    os.makedirs(path, exist_ok=True)

# -----------------------------
# GET VALID IMAGE FILES
# -----------------------------
images = [
    img for img in os.listdir(IMAGES_DIR)
    if img.endswith(".jpg") and
    os.path.exists(os.path.join(LABELS_DIR, img.replace(".jpg", ".txt")))
]

random.shuffle(images)

split_index = int(len(images) * SPLIT_RATIO)
train_images = images[:split_index]
val_images = images[split_index:]

# -----------------------------
# COPY FILES
# -----------------------------
def copy_files(image_list, img_dest, lbl_dest):
    for img in image_list:
        lbl = img.replace(".jpg", ".txt")

        shutil.copy(
            os.path.join(IMAGES_DIR, img),
            os.path.join(img_dest, img)
        )

        shutil.copy(
            os.path.join(LABELS_DIR, lbl),
            os.path.join(lbl_dest, lbl)
        )

copy_files(train_images, TRAIN_IMG_DIR, TRAIN_LBL_DIR)
copy_files(val_images, VAL_IMG_DIR, VAL_LBL_DIR)

print("✅ Dataset split completed")
print(f"📊 Training images: {len(train_images)}")
print(f"📊 Validation images: {len(val_images)}")





from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.info()