"""
Module 1: Plant Disease Detection
----------------------------------
Fine-tunes a MobileNetV2 (or ResNet50) CNN on a leaf image dataset
(e.g. PlantVillage) to classify crop health / disease.

Expected data layout (standard ImageFolder style):

    data/
      train/
        Tomato___Late_blight/
          img1.jpg
          img2.jpg
        Tomato___healthy/
          img1.jpg
        Potato___Early_blight/
          ...
      val/
        Tomato___Late_blight/
        Tomato___healthy/
        ...

Download PlantVillage (or your dataset of choice) and arrange it this
way, or point --train_dir / --val_dir at your own split.

Usage:
    python train_disease_model.py \
        --train_dir data/train \
        --val_dir data/val \
        --backbone mobilenet \
        --epochs 15 \
        --output_dir models/disease_model
"""

import argparse
import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess


IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def build_datasets(train_dir, val_dir, preprocess_fn):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_ds.class_names

    # Light augmentation to reduce overfitting on the (mostly lab-condition)
    # PlantVillage images, and help generalization to real field photos.
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15),
    ])

    def prep_train(x, y):
        x = augment(x, training=True)
        x = preprocess_fn(x)
        return x, y

    def prep_val(x, y):
        x = preprocess_fn(x)
        return x, y

    train_ds = train_ds.map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(prep_val, num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names


def build_model(num_classes, backbone="mobilenet"):
    if backbone == "mobilenet":
        base = MobileNetV2(
            input_shape=IMG_SIZE + (3,),
            include_top=False,
            weights="imagenet",
        )
    elif backbone == "resnet50":
        base = ResNet50(
            input_shape=IMG_SIZE + (3,),
            include_top=False,
            weights="imagenet",
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    base.trainable = False  # stage 1: freeze backbone

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model, base


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--backbone", choices=["mobilenet", "resnet50"], default="mobilenet")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine_tune_epochs", type=int, default=8)
    parser.add_argument("--fine_tune_at", type=int, default=100,
                        help="Unfreeze backbone layers from this index onward during stage 2")
    parser.add_argument("--output_dir", default="models/disease_model")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    preprocess_fn = mobilenet_preprocess if args.backbone == "mobilenet" else resnet_preprocess
    train_ds, val_ds, class_names = build_datasets(args.train_dir, args.val_dir, preprocess_fn)
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    model, base = build_model(num_classes, args.backbone)
    compile_model(model, lr=1e-3)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_accuracy"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(args.output_dir, "best_stage1.keras"),
            save_best_only=True, monitor="val_accuracy",
        ),
    ]

    print("\n=== Stage 1: training classification head (backbone frozen) ===")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    print("\n=== Stage 2: fine-tuning top backbone layers ===")
    base.trainable = True
    for layer in base.layers[:args.fine_tune_at]:
        layer.trainable = False

    compile_model(model, lr=1e-5)  # much lower LR for fine-tuning
    callbacks[-1] = tf.keras.callbacks.ModelCheckpoint(
        os.path.join(args.output_dir, "best_finetuned.keras"),
        save_best_only=True, monitor="val_accuracy",
    )
    model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, callbacks=callbacks)

    final_path = os.path.join(args.output_dir, "disease_model.keras")
    model.save(final_path)

    with open(os.path.join(args.output_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    print(f"\nSaved final model to {final_path}")
    print(f"Saved class names to {os.path.join(args.output_dir, 'class_names.json')}")


if __name__ == "__main__":
    main()
