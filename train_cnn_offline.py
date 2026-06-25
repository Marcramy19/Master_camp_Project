import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'data', 'train', 'with_label')

def train_cnn():
    print("🔄 Setting up Data Pipeline with Augmentation...")
    
    # 1. Load images directly from folders (clean/empty = 0, dirty/full = 1)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(160, 160), # MobileNet works well with 160x160
        batch_size=8
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(160, 160),
        batch_size=8
    )

    # 2. Data Augmentation (Crucial for small datasets!)
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
    ])

    # 3. Build the CNN Model (Transfer Learning)
    print("🧠 Building MobileNetV2 CNN...")
    base_model = MobileNetV2(input_shape=(160, 160, 3), include_top=False, weights='imagenet')
    base_model.trainable = False # Freeze the base (we only train the top layers)

    model = models.Sequential([
        data_augmentation,
        layers.Lambda(preprocess_input), # Normalize pixels for MobileNet
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5), # Prevent overfitting
        layers.Dense(1, activation='sigmoid') # Binary classification (Full vs Empty)
    ])

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    # 4. Train the Model
    print(" Training CNN (This might take a few minutes on CPU)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15 # 15 epochs is usually enough for transfer learning
    )

    # 5. Save the Model
    model_folder = os.path.join(BASE_DIR, 'models')
    os.makedirs(model_folder, exist_ok=True)
    model_path = os.path.join(model_folder, 'cnn_model.keras')
    
    model.save(model_path)
    print(f"\n✅ CNN Model successfully saved to {model_path}!")

if __name__ == '__main__':
    train_cnn()