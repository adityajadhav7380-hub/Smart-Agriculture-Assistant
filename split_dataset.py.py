import os
import shutil
import random
from pathlib import Path

# ============================================================
# SETTINGS
# ============================================================

# CHANGE THIS to the location of your PlantVillage "color" folder
SOURCE_DIR = r"E:\plant di\all data\PlantVillage-Dataset-master\raw\color" \
""

# Your project data folder
OUTPUT_DIR = r"E:\plant di\data"

# 80% images for training
TRAIN_RATIO = 0.80

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# Random seed makes the same split every time
random.seed(42)


# ============================================================
# CREATE TRAIN AND VALIDATION FOLDERS
# ============================================================

train_dir = os.path.join(OUTPUT_DIR, "train")
val_dir = os.path.join(OUTPUT_DIR, "val")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)


# ============================================================
# CHECK SOURCE DATASET
# ============================================================

if not os.path.exists(SOURCE_DIR):
    print("\nERROR: Dataset folder not found!")
    print("Current SOURCE_DIR:")
    print(SOURCE_DIR)
    print("\nPlease change SOURCE_DIR to your actual raw\\color folder.")
    exit()

print("=" * 60)
print("       PLANTVILLAGE DATASET SPLITTER")
print("=" * 60)

print("\nSource:")
print(SOURCE_DIR)

print("\nOutput:")
print(OUTPUT_DIR)


# ============================================================
# FIND DISEASE CLASS FOLDERS
# ============================================================

class_folders = [
    folder for folder in Path(SOURCE_DIR).iterdir()
    if folder.is_dir()
]

if not class_folders:
    print("\nERROR: No class folders found!")
    print("Make sure raw\\color contains disease folders.")
    exit()

print(f"\nFound {len(class_folders)} classes.\n")


# ============================================================
# PROCESS EACH CLASS
# ============================================================

total_train = 0
total_val = 0

for class_folder in sorted(class_folders):

    class_name = class_folder.name

    # Find images
    images = [
        file for file in class_folder.iterdir()
        if file.is_file() and file.suffix in IMAGE_EXTENSIONS
    ]

    if len(images) == 0:
        print(f"SKIPPING: {class_name} - no images found")
        continue

    # Shuffle images
    random.shuffle(images)

    # Calculate training count
    train_count = int(len(images) * TRAIN_RATIO)

    train_images = images[:train_count]
    val_images = images[train_count:]

    # Create class folders
    train_class_dir = os.path.join(train_dir, class_name)
    val_class_dir = os.path.join(val_dir, class_name)

    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(val_class_dir, exist_ok=True)

    # Copy training images
    for image in train_images:
        destination = os.path.join(train_class_dir, image.name)

        if not os.path.exists(destination):
            shutil.copy2(image, destination)

    # Copy validation images
    for image in val_images:
        destination = os.path.join(val_class_dir, image.name)

        if not os.path.exists(destination):
            shutil.copy2(image, destination)

    total_train += len(train_images)
    total_val += len(val_images)

    print(
        f"{class_name}: "
        f"{len(images)} total | "
        f"{len(train_images)} train | "
        f"{len(val_images)} validation"
    )


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("DATASET SPLIT COMPLETED!")
print("=" * 60)

print(f"\nTraining images:   {total_train}")
print(f"Validation images: {total_val}")
print(f"Total images:      {total_train + total_val}")

print("\nCreated folders:")

print(train_dir)
print(val_dir)

print("\nYou can now train your disease detection model.")