# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 13:43:16 2025

@author: jayav
"""

import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Background and UI style
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background-image: url("https://wallpaperbat.com/img/158746-medical-desktop-background.jpg");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
        background-position: center;
    }

    .main {
        background-color: rgba(255, 255, 255, 0.9);
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
    }

    .title {
        color: white;
       text-align: center;
       font-size: 36px;
       font-weight: bold;
   }

   h1, h2, h3, h4, h5, h6, p, label, div {
       color: white !important;
   }
    }
    </style>
""", unsafe_allow_html=True)



##################################################################################################
st.title("Lung Nodule Classification")
st.subheader("Upload a CT scan patch (64×64) to classify")

# Load trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("lung_nodule_model.h5")
    return model

model = load_model()

uploaded_file = st.file_uploader("Upload a CT image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    #st.image(image, caption="Uploaded Image", use_column_width=False, width=200)
    

    # Preprocess
    #img = image.resize((64, 64))
    #img_array = np.array(img) / 255.0
   # img_array = img_array.reshape(1, 64, 64, 1)
 #########################################################################   
    # Preprocess
    img = image.resize((64, 64))
    img_array = np.array(img).astype(np.float32)

# Only normalize if values are in 0–255 range
    if img_array.max() > 1:
        img_array = img_array / 255.0

    img_array = img_array.reshape(1, 64, 64, 1)
##############################################################################

    # Prediction
    prediction = model.predict(img_array)[0][0]
    result = "🟢 Benign" if prediction < 0.5 else "🔴 Malignant"
    st.markdown(f"### Prediction: {result}")
    #st.write(f"Confidence: {prediction:.2f}" if prediction >= 0.5 else f"Confidence: { prediction:.2f}")
