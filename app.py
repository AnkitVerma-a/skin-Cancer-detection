import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.title("Mole & Skin Cancer Identifier")
st.warning("Student project only, not a medical diagnosis. Please see a doctor.")

model = tf.keras.models.load_model("skin_model.keras")

file = st.file_uploader("Upload a skin lesion photo", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)
    x = np.array(img.resize((224, 224)), dtype="float32")
    score = model.predict(x[None])[0][0]
    if score > 0.5:
        st.error("Model prediction: Malignant (possibly cancerous)")
    else:
        st.success("Model prediction: Benign (likely non-cancerous). The model can miss cancers.")
