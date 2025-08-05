import os
import h5py
import numpy as np
from PIL import Image

# === Path to folder containing .mat files ===
input_folder = r'C:\Users\CDU\Desktop\vishnu\BrainTumor'
output_folder = r'C:\Users\CDU\Desktop\vishnu\BrainTumor\yes'  # Save as tumor-positive

os.makedirs(output_folder, exist_ok=True)

def convert_mat_to_jpg(mat_path, save_path):
    try:
        with h5py.File(mat_path, 'r') as f:
            # CJData format
            image_data = np.array(f['cjdata']['image'])

            # Convert from MATLAB's column-major to row-major
            image = image_data.T

            # Normalize image to 0-255 and convert to uint8
            image = (image - np.min(image)) / (np.max(image) - np.min(image)) * 255
            image = image.astype(np.uint8)

            # Convert to RGB and save
            img_pil = Image.fromarray(image).convert("RGB")
            img_pil.save(save_path)

    except Exception as e:
        print(f"❌ Failed for {mat_path}: {e}")

# === Loop through all .mat files ===
for i, filename in enumerate(os.listdir(input_folder)):
    if filename.endswith('.mat'):
        mat_path = os.path.join(input_folder, filename)
        save_path = os.path.join(output_folder, f"tumor_{i}.jpg")
        convert_mat_to_jpg(mat_path, save_path)

print("✅ All .mat files converted to .jpg")
