
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Smart Thermal Rescue System",
    page_icon="🚨",
    layout="wide"
)

# Load model
MODEL_PATH = "/content/drive/MyDrive/Thermal_Rescue_Project/training_runs/thermal_yolov8/weights/best.pt"
model = YOLO(MODEL_PATH)

# Dashboard title
st.title("🚨 Smart Thermal Rescue System")
st.write("AI-powered human detection using thermal images")

st.divider()

# Upload image
uploaded_file = st.file_uploader(
    "Upload a Thermal Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Thermal Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Persons"):

        results = model.predict(
            source=np.array(image),
            conf=0.25,
            imgsz=640
        )

        result = results[0]
        person_count = len(result.boxes)

        # Display detection
        annotated_image = result.plot()

        st.subheader("Detection Results")
        st.image(
            annotated_image[:, :, ::-1],
            use_container_width=True
        )

        # Person count
        st.metric("Detected Persons", person_count)

        # Rescue alert
        if person_count == 0:
            st.info("No person detected.")

        elif person_count <= 2:
            st.warning("🚨 PERSON DETECTED - Potential rescue required")

        else:
            st.error("🚨 MULTIPLE PERSONS DETECTED - High-priority alert")

        # Confidence scores
        if person_count > 0:
            st.subheader("Detection Confidence")

            for i, box in enumerate(result.boxes):
                confidence = float(box.conf[0])
                st.write(f"Person {i+1}: {confidence:.2%}")

st.divider()
st.caption("Smart Thermal Rescue System | YOLOv8 AI Detection")
