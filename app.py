
import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.set_page_config(
    page_title="Underwater Crack Detection",
    page_icon="🌊",
    layout="wide"
)

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

st.title("🌊 Underwater Concrete Crack Detection")
st.write("AI-based crack detection using the YOLO26n model")

uploaded_file = st.file_uploader(
    "Upload an underwater concrete image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Cracks"):
        with st.spinner("Detecting cracks..."):
            results = model.predict(
                source=image,
                conf=0.25,
                imgsz=640,
                device="cpu"
            )

            result_image = results[0].plot()

            st.subheader("Detection Result")
            st.image(
                result_image,
                channels="BGR",
                use_container_width=True
            )

            st.success("Crack detection completed!")
            st.write("Detected cracks:", len(results[0].boxes))
