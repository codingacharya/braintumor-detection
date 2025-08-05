import streamlit as st
import numpy as np
from PIL import Image
import h5py
import os
import pandas as pd
from io import BytesIO
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# === Load pre-trained Keras model ===
@st.cache_resource
def load_brain_model():
    return load_model("brain_tumor_model.h5")

model = load_brain_model()

# === Helper: Process image ===
def preprocess_image(img_pil):
    img_pil = img_pil.resize((128, 128))
    img = img_to_array(img_pil) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# === Helper: Handle .mat file ===
def mat_to_image(uploaded_mat):
    try:
        with h5py.File(uploaded_mat, 'r') as f:
            image_data = np.array(f['cjdata']['image']).T
            image = Image.fromarray(image_data).convert("RGB")
            return image
    except Exception as e:
        st.error(f"Failed to extract image from .mat: {e}")
        return None

# === Title & Info ===
st.title("🧠 Brain Tumor Detection")
st.write("Upload an MRI image (`.jpg`, `.png`, or `.mat`) to check for brain tumor.")

# === Upload file ===
uploaded_file = st.file_uploader("Upload MRI image", type=["jpg", "jpeg", "png", "mat"])

if uploaded_file is not None:
    file_type = uploaded_file.name.split('.')[-1].lower()

    # === Extract image ===
    if file_type == "mat":
        st.info("Extracting image from `.mat` file...")
        image = mat_to_image(uploaded_file)
    else:
        image = Image.open(uploaded_file).convert("RGB")

    if image is not None:
        st.image(image, caption="Uploaded MRI", use_column_width=True)

        # === Predict ===
        with st.spinner("Predicting..."):
            processed = preprocess_image(image)
            prediction = model.predict(processed)[0][0]
            label = "🧠 Brain Tumor Detected" if prediction >= 0.5 else "✅ No Tumor Detected"
            confidence = float(prediction * 100)

        # === Show Results ===
        st.subheader("Prediction:")
        st.write(label)
        st.metric(label="Confidence", value=f"{confidence:.2f}%")

        # === Download Report ===
        report_df = pd.DataFrame({
            "File": [uploaded_file.name],
            "Prediction": [label],
            "Confidence": [f"{confidence:.2f}%"]
        })

        csv = report_df.to_csv(index=False).encode()
        st.download_button("📄 Download Report (CSV)", csv, "tumor_report.csv", "text/csv")

# === Sidebar Info ===
st.sidebar.title("🧬 About")
st.sidebar.info("""
This app uses a deep learning model (CNN) trained on brain MRI images to detect tumors.
Supported formats:
- `.jpg`, `.jpeg`, `.png` — direct MRI scan images
- `.mat` — MATLAB files from datasets like CJData

Model: `brain_tumor_model.h5`  
Image Size: `128x128x3`  
""")
