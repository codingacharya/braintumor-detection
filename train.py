import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# === CONFIGURATION ===
DATA_DIR = r'C:\Users\CDU\Desktop\vishnu\BrainTumor'  # 🔁 Replace with your dataset folder
IMG_SIZE = 128
EPOCHS = 10
BATCH_SIZE = 32

def load_data(data_dir, img_size):
    X = []
    y = []

    for label in ['yes', 'no']:
        class_num = 1 if label == 'yes' else 0
        folder_path = os.path.join(data_dir, label)

        if not os.path.exists(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            continue

        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)
            try:
                img = Image.open(file_path).convert('RGB')
                img = img.resize((img_size, img_size))
                X.append(np.array(img))
                y.append(class_num)
            except Exception as e:
                print(f"⚠️ Could not load {file_path}: {e}")
    
    return np.array(X), np.array(y)

# === Load and Preprocess ===
print("📥 Loading data...")
X, y = load_data(DATA_DIR, IMG_SIZE)

print(f"✅ Loaded {len(X)} images.")

X = X / 255.0  # Normalize
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Data Augmentation ===
datagen = ImageDataGenerator(rotation_range=20, zoom_range=0.1, horizontal_flip=True)
datagen.fit(X_train)

# === CNN Model ===
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # For binary classification
])

model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# === Train ===
print("🚀 Training model...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_test, y_test),
    epochs=EPOCHS
)

# === Save Model ===
model.save("brain_tumor_model.h5")
print("✅ Model saved as 'brain_tumor_model.h5'")

# === Plot ===
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
plt.title("Model Accuracy Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()
