# scripts/train_model.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_DIR = os.path.join(BASE_DIR, "data", "features")
MODELS_DIR = os.path.join(BASE_DIR, "model")

os.makedirs(MODELS_DIR, exist_ok=True)

print("Loading preprocessed feature arrays...")
X_train = np.load(os.path.join(FEATURES_DIR, "X_train.npy"))
y_train = np.load(os.path.join(FEATURES_DIR, "y_train.npy"))
X_val = np.load(os.path.join(FEATURES_DIR, "X_val.npy"))
y_val = np.load(os.path.join(FEATURES_DIR, "y_val.npy"))

# Encode string emotion labels into numeric integers
encoder = LabelEncoder()
y_train_enc = encoder.fit_transform(y_train)
y_val_enc = encoder.transform(y_val)

# Save class mappings for inference
np.save(os.path.join(MODELS_DIR, "classes.npy"), encoder.classes_)
print(f"Detected Emotion Classes: {list(encoder.classes_)}")

# Reshape inputs for 2D CNN (Batch, Height, Width, Channels) -> (N, 80, 130, 1)
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

# Handle class imbalance across emotions with computed class weights
class_weights = compute_class_weight('balanced', classes=np.unique(y_train_enc), y=y_train_enc)
class_weight_dict = dict(enumerate(class_weights))

def build_hybrid_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    
    # 2D CNN Block 1
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    # 2D CNN Block 2
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    # Reshape for BiLSTM temporal processing: (Batch, TimeSteps, Features)
    # Height becomes time/width features, flattening remaining spatial dimensions
    _, h, w, c = x.shape
    x = layers.Reshape((w, h * c))(x)
    
    # Bidirectional LSTM Block
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)
    x = layers.Dropout(0.4)(x)
    
    # Fully Connected Classification Head
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return models.Model(inputs=inputs, outputs=outputs)

model = build_hybrid_model(X_train.shape[1:], len(encoder.classes_))
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Callbacks for early stopping and saving best weights
cb = [
    callbacks.EarlyStopping(patience=12, restore_best_weights=True, monitor='val_loss', verbose=1),
    callbacks.ModelCheckpoint(
        os.path.join(MODELS_DIR, "best_emotion_model.keras"),
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1
    )
]

print("\nStarting Hybrid CNN + BiLSTM Model Training...")
history = model.fit(
    X_train, y_train_enc,
    validation_data=(X_val, y_val_enc),
    epochs=50,
    batch_size=32,
    class_weight=class_weight_dict,
    callbacks=cb,
    verbose=1
)

print("\n✅ Training Complete! Best model saved to model/best_emotion_model.keras")