# app.py

import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
import io

# Path to your .keras model file
model_path = 'Unet.keras' 

mask_shape = (128,128)

size_x = 148
size_y = 148
crop_size = 10

# Load the model once
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Functions from your original code
def prep_image(image, crop_size, size_y, size_x):
    prepd_image = cv2.resize(image, (size_y, size_x))
    prepd_image = prepd_image[crop_size:-crop_size, crop_size:-crop_size]
    return prepd_image

def predict(img_array):
    original_height, original_width = img_array.shape[:2]
    print(img_array.shape)
    img = prep_image(img_array, crop_size, size_y, size_x)
    img = np.array(img) / 255.0
    img_exp = np.expand_dims(img, axis=0)
    predicted_mask = model.predict(img_exp)
    predicted_mask = predicted_mask.reshape(mask_shape)
    return predicted_mask, original_height, original_width

def create_binarymask(predicted_mask, threshold=0.05):
    binary_mask = (predicted_mask >= threshold).astype(np.uint8) * 255
    return binary_mask

# Streamlit UI
st.title("Water Body Segmentation and Surface Area Estimator")

uploaded_file = st.file_uploader("Upload a satellite image of a water body", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # Read image as numpy array
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_cv2 = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.subheader("Original Image")
    img_col, _ = st.columns([1, 2])  # Original image takes 1/3rd, rest is empty space
    with img_col:
        st.image(
            cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True
        )

    # Predict mask
    predicted_mask, original_height, original_width = predict(img_cv2)

    # Create binary mask
    binary_mask = create_binarymask(predicted_mask, threshold=0.9)

    # Resize binary mask to original dimensions
    binary_mask_resized = cv2.resize(binary_mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)

    # Display all 3 images in one row
    st.subheader("Segmentation Outputs")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Predicted Mask**")
        fig1, ax1 = plt.subplots()
        ax1.imshow(predicted_mask, cmap='gray')
        ax1.axis('off')
        st.pyplot(fig1, clear_figure=True)

    with col2:
        st.markdown("**Binary Mask**")
        fig2, ax2 = plt.subplots()
        ax2.imshow(binary_mask, cmap='gray')
        ax2.axis('off')
        st.pyplot(fig2, clear_figure=True)

    with col3:
        st.markdown(f"**Resized Binary Mask**<br>({original_width}×{original_height})", unsafe_allow_html=True)
        fig3, ax3 = plt.subplots()
        ax3.imshow(binary_mask_resized, cmap='gray')
        ax3.axis('off')
        st.pyplot(fig3, clear_figure=True)

    # Pixel count
    water_pixel_count = np.sum(binary_mask_resized == 255)
    total_pixel_count = binary_mask_resized.size

    # Conversion input
    meters_per_pixel = st.number_input(
        "Enter meters per pixel (side length). Example: 1 means 1m x 1m per pixel.",
        min_value=0.0001,
        value=1.0,
        step=0.1
    )

    area_sqm = water_pixel_count * (meters_per_pixel ** 2)
    water_fraction = water_pixel_count / total_pixel_count

    st.success(f"✅ Estimated Water Surface Area: **{area_sqm:.2f} square meters**")
    st.info(f"Water covers **{water_fraction*100:.2f}%** of the image")


    st.download_button(
        label="Download Resized Binary Mask",
        data=cv2.imencode('.png', binary_mask_resized)[1].tobytes(),
        file_name="resized_binary_mask.png",
        mime="image/png"
    )
