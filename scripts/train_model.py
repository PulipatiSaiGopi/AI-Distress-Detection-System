
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models

BASE_DIR = Path(__file__).resolve().parents[1]
FEATURES_DIR = BASE_DIR / "data" / "features"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_split(split):
    X_path = FEATURES_DIR / f"X_{split}.npy"
    y_path = FEATURES_DIR / f"y_{split}.npy"

    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing features for {split}. Run scripts/extract_features.py first."
        )

    X = np.load(X_path).astype(np.float32)
    y = np.load(y_path, allow_pickle=False).astype(str)

    if X.ndim != 3 or X.shape[1:] != (80, 130):
        raise ValueError(f"{split}: expected (N, 80, 130), received {X.shape}")

    if len(X) != len(y):
        raise ValueError(f"{split}: feature and label counts differ.")

    if len(X) == 0:
        raise ValueError(f"{split}: no training examples found.")

    return X, y


def build_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.30)(x)

    # Convert frequency/time feature maps into a temporal sequence.
    x = layers.Permute((2, 1, 3))(x)
    shape = x.shape
    x = layers.Reshape((int(shape[1]), int(shape[2]) * int(shape[3])))(x)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False)
    )(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs)


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)

    unknown = set(y_val) - set(encoder.classes_)
    if unknown:
        raise ValueError(
            f"Validation contains classes absent from training: {sorted(unknown)}. "
            "Review your speaker-based split."
        )

    y_val_encoded = encoder.transform(y_val)

    # Save class order used by the output neurons.
    np.save(MODEL_DIR / "classes.npy", encoder.classes_, allow_pickle=False)

    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]

    class_ids = np.unique(y_train_encoded)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=class_ids,
        y=y_train_encoded,
    )
    class_weight_dict = dict(zip(class_ids.tolist(), weights.tolist()))

    model = build_model(X_train.shape[1:], len(encoder.classes_))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    checkpoint = MODEL_DIR / "best_emotion_model.keras"
    training_callbacks = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=str(checkpoint),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    model.fit(
        X_train,
        y_train_encoded,
        validation_data=(X_val, y_val_encoded),
        epochs=30,
        batch_size=32,
        class_weight=class_weight_dict,
        callbacks=training_callbacks,
        verbose=1,
    )

    # Reload the checkpoint and report validation performance.
    best_model = tf.keras.models.load_model(checkpoint)
    loss, accuracy = best_model.evaluate(X_val, y_val_encoded, verbose=0)

    print("\nTraining finished.")
    print(f"Saved model: {checkpoint}")
    print(f"Saved labels: {MODEL_DIR / 'classes.npy'}")
    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy * 100:.2f}%")
    print("These are validation results, not independent test-set results.")


if __name__ == "__main__":
    main()
