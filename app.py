
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Animals-10 Classifier",
    page_icon="🐾"
)

CLASS_NAMES = [
    "Butterfly", "Cat", "Chicken", "Cow", "Dog",
    "Elephant", "Horse", "Sheep", "Spider", "Squirrel"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "resnet_small_best.keras"
    )

model = load_model()

st.title("🐾 Animals-10 Classifier")
st.write("Upload an image to identify the animal.")

uploaded_file = st.file_uploader(
    "Upload an animal image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image",
             use_container_width=True)

    if st.button("Classify Image"):
        img = image.resize((128, 128))
        img_array = np.array(img, dtype=np.uint8)
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)

        predicted_index = np.argmax(predictions[0])
        confidence = predictions[0][predicted_index]

        st.success(
            f"Prediction: {CLASS_NAMES[predicted_index]}"
        )

        st.write(f"Confidence: {confidence * 100:.2f}%")
