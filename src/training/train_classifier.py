"""Training entry point for the optional MobileNetV2 image classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.classification.classifier import (
    CLASSIFIER_IMAGE_SIZE,
    DEFAULT_CLASSIFIER_DATA_DIR,
    DEFAULT_CLASSIFIER_MODEL_PATH,
    validate_classifier_dataset,
)
from src.config import CANONICAL_CLASSES, DEFAULT_CLASS_NAMES_PATH


def train_classifier(
    data_dir: Path = DEFAULT_CLASSIFIER_DATA_DIR,
    model_path: Path = DEFAULT_CLASSIFIER_MODEL_PATH,
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH,
    batch_size: int = 32,
    epochs: int = 25,
    seed: int = 42,
) -> Path:
    """Train the standalone MobileNetV2 classifier on CANONICAL_CLASSES."""
    counts = validate_classifier_dataset(data_dir)
    print("Classifier dataset image counts:", counts)

    class_names = list(CANONICAL_CLASSES)
    class_names_path.write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")

    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
        rotation_range=15,
        width_shift_range=0.12,
        height_shift_range=0.12,
        zoom_range=0.12,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
    )
    train_data = train_datagen.flow_from_directory(
        str(data_dir),
        classes=class_names,
        target_size=CLASSIFIER_IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=seed,
    )
    val_data = val_datagen.flow_from_directory(
        str(data_dir),
        classes=class_names,
        target_size=CLASSIFIER_IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=seed,
    )

    print("Class index mapping:", train_data.class_indices)
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*CLASSIFIER_IMAGE_SIZE, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*CLASSIFIER_IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.25)(x)
    outputs = Dense(len(class_names), activation="softmax")(x)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        ModelCheckpoint(
            str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    model.fit(train_data, validation_data=val_data, epochs=epochs, callbacks=callbacks)
    print(f"Classifier training complete. Best model: {model_path}")
    return model_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the optional MobileNetV2 four-class image classifier."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CLASSIFIER_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CLASSIFIER_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_classifier(
        data_dir=args.data_dir,
        model_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
