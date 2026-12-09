```python
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
from pathlib import Path
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="AI Thermal Rescue",
    page_icon="🚨",
    layout="wide"
)

# Load model
MODEL_PATH = Path(__file__).parent / "best.pt"

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

model = load_model()

# Dashboard title
st.title("🚨 AI Thermal Rescue")
st.write("AI-powered human detection using thermal images")

st.divider()

# Multiple image upload
uploaded_files = st.file_uploader(
    "Upload Thermal Images (Select 100+ images together)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:

    st.success(f"✅ {len(uploaded_files)} thermal images selected.")

    if st.button("🚨 Start Batch Detection", type="primary"):

        total_images = len(uploaded_files)
        progress_bar = st.progress(0)
        status_text = st.empty()

        total_persons = 0
        images_with_persons = 0
        summary = []

        st.subheader("Batch Detection Results")

        for index, uploaded_file in enumerate(uploaded_files):

            try:
                image = Image.open(uploaded_file).convert("RGB")

                # YOLO prediction
                results = model.predict(
                    source=np.array(image),
                    conf=0.25,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]
                person_count = len(result.boxes)

                total_persons += person_count

                if person_count > 0:
                    images_with_persons += 1

                # Annotated image
                annotated_image = result.plot()[:, :, ::-1]

                # Priority status
                if person_count == 0:
                    alert = "No detection"
                elif person_count <= 2:
                    alert = "Rescue review required"
                else:
                    alert = "High priority"

                summary.append({
                    "Image": uploaded_file.name,
                    "Persons Detected": person_count,
                    "Status": alert
                })

                # Display individual results
                with st.expander(
                    f"Image {index + 1}: {uploaded_file.name} "
                    f"— {person_count} person(s)",
                    expanded=False
                ):

                    col1, col2 = st.columns(2)

                    with col1:
                        st.image(
                            image,
                            caption="Original Thermal Image",
                            use_container_width=True
                        )

                    with col2:
                        st.image(
                            annotated_image,
                            caption="AI Detection Result",
                            use_container_width=True
                        )

                    st.metric("Detected Persons", person_count)

                    if person_count == 0:
                        st.info("No person detected.")

                    elif person_count <= 2:
                        st.warning(
                            "🚨 PERSON DETECTED - Potential rescue required"
                        )

                    else:
                        st.error(
                            "🚨 MULTIPLE PERSONS DETECTED - High-priority alert"
                        )

                    if person_count > 0:
                        st.write("Detection Confidence")

                        for i, box in enumerate(result.boxes):
                            confidence = float(box.conf[0])
                            st.write(
                                f"Person {i + 1}: {confidence:.2%}"
                            )

            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")

                summary.append({
                    "Image": uploaded_file.name,
                    "Persons Detected": "Error",
                    "Status": "Processing failed"
                })

            # Update progress
            progress_bar.progress((index + 1) / total_images)

            status_text.write(
                f"Processing image {index + 1} of {total_images}"
            )

        # Final summary
        status_text.success("✅ Batch processing completed!")

        st.divider()
        st.header("📊 Overall Rescue Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("Images Processed", total_images)
        col2.metric("Images With Detections", images_with_persons)
        col3.metric("Total Person Detections", total_persons)

        st.subheader("Image-wise Detection Report")

        summary_df = pd.DataFrame(summary)
        st.dataframe(summary_df, use_container_width=True)

        # Download report
        csv = summary_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Detection Report",
            data=csv,
            file_name="thermal_rescue_report.csv",
            mime="text/csv"
        )

st.divider()

st.caption(
    "AI Thermal Rescue | YOLO-based Thermal Human Detection"
)
```
