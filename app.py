
import streamlit as st
import easyocr
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import io
import time

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SmartText Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("SmartText Detection")
st.write("Detect, extract and visualize text regions in images.")

# ---------------- OCR MODEL ----------------

@st.cache_resource
def load_reader():
    return easyocr.Reader(['en'], gpu=False)

# ---------------- SIDEBAR ----------------

st.sidebar.header("Detection Settings")

confidence_threshold = st.sidebar.slider(
    "Minimum recognition confidence",
    0.0, 1.0, 0.40, 0.05
)

text_threshold = st.sidebar.slider(
    "Text detection threshold",
    0.1, 0.9, 0.7, 0.05
)

low_text = st.sidebar.slider(
    "Low text threshold",
    0.1, 0.9, 0.4, 0.05
)

link_threshold = st.sidebar.slider(
    "Text linking threshold",
    0.1, 0.9, 0.4, 0.05
)

canvas_size = st.sidebar.select_slider(
    "Detection canvas size",
    options=[1280, 1600, 1920, 2560],
    value=1920
)

mag_ratio = st.sidebar.slider(
    "Image magnification",
    1.0, 2.0, 1.0, 0.25
)

# ---------------- IMAGE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=[
        "png",
        "jpg",
        "jpeg",
        "webp",
        "bmp",
        "tiff",
        "tif",
        "gif"
    ],
    help="Supported formats: PNG, JPG, JPEG, WEBP, BMP, TIFF and GIF."
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    st.subheader("Uploaded Image")
    st.image(image_np, use_container_width=True)

    if st.button("Detect Text", type="primary"):

        try:
            with st.spinner("Loading model and detecting text..."):

                reader = load_reader()

                start_time = time.time()

                results = reader.readtext(
                    image_np,
                    text_threshold=text_threshold,
                    low_text=low_text,
                    link_threshold=link_threshold,
                    canvas_size=canvas_size,
                    mag_ratio=mag_ratio
                    )
                processing_time = time.time() - start_time

            # Filter low-confidence detections
            filtered_results = [
                result for result in results
                if result[2] >= confidence_threshold
            ]

            # Draw bounding boxes
            annotated = image_np.copy()

            for bbox, text, confidence in filtered_results:

                points = np.array(
                    bbox, dtype=np.int32
                )

                cv2.polylines(
                    annotated,
                    [points],
                    True,
                    (0, 255, 0),
                    3
                )

                x, y = points[0]

                cv2.putText(
                    annotated,
                    f"{confidence:.2f}",
                    (int(x), max(20, int(y) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )

            # ---------------- METRICS ----------------

            st.divider()
            st.subheader("Detection Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total detected", len(results))
            col2.metric("Accepted", len(filtered_results))
            col3.metric("Processing time", f"{processing_time:.2f}s")

            # ---------------- IMAGE COMPARISON ----------------

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original")
                st.image(image_np, use_container_width=True)

            with col2:
                st.subheader("Detected Text")
                st.image(annotated, use_container_width=True)

            # ---------------- TEXT RESULTS ----------------

            st.divider()
            st.subheader("Extracted Text")

            if filtered_results:

                data = []

                for bbox, text, confidence in filtered_results:

                    data.append({
                        "Text": text,
                        "Confidence": round(float(confidence), 4),
                        "Bounding Box": str(
                            np.array(bbox, dtype=int).tolist()
                        )
                    })

                df = pd.DataFrame(data)

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download extracted text CSV",
                    df.to_csv(index=False),
                    "detected_text.csv",
                    "text/csv"
                )

            else:
                st.warning("No text detected above the selected threshold.")

            # ---------------- DOWNLOAD ANNOTATED IMAGE ----------------

            output = io.BytesIO()

            Image.fromarray(annotated).save(output, format="PNG")

            st.download_button(
                "Download annotated image",
                output.getvalue(),
                "annotated_image.png",
                "image/png"
            )

        except Exception as e:
            st.error(f"Detection failed: {e}")

else:
    st.info("Upload an image to begin text detection.")

st.divider()
st.caption("SmartText Detection | TypeInPic Task 4 Prototype")
