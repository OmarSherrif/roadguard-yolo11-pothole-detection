from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

st.set_page_config(page_title="RoadGuard AI | Pothole Detection", page_icon="🛣️", layout="wide")

MODEL_PATH = Path(__file__).resolve().parent / "model" / "best.pt"

@st.cache_resource(show_spinner="Loading the trained YOLO11 model...")
def load_detector():
    return YOLO(str(MODEL_PATH))

st.title("🛣️ RoadGuard AI")
st.caption("Real-world pothole detection · YOLO11n · NTI Computer Vision project")
st.markdown("Upload a road photograph to locate possible potholes with bounding boxes and confidence scores.")

if not MODEL_PATH.is_file():
    st.error("The trained weights file `model/best.pt` is missing.")
    st.info("Train the model in the Colab notebook, download its `best.pt` checkpoint, and upload it into the `model/` directory of this repository.")
    st.stop()

with st.sidebar:
    st.header("Detection settings")
    confidence = st.slider("Confidence threshold", min_value=0.05, max_value=0.90, value=0.25, step=0.05)
    image_size = st.select_slider("Inference image size", options=[320, 480, 640, 800], value=640)
    st.divider()
    st.markdown("**Model:** YOLO11n (fine-tuned)")
    st.markdown("**Task:** Object detection")
    st.markdown("**Dataset:** Roboflow Pothole Detection v1")
    st.caption("Demo only. Outputs are not a road-safety certification or a measurement of pothole severity.")

uploaded_file = st.file_uploader("Choose a JPG or PNG road image", type=["jpg", "jpeg", "png"])
if uploaded_file is None:
    st.info("Upload an image to run inference.")
    st.stop()

try:
    image = Image.open(uploaded_file).convert("RGB")
except (UnidentifiedImageError, OSError):
    st.error("Could not read the image. Try a valid JPG or PNG file.")
    st.stop()

model = load_detector()
with st.spinner("Detecting potholes..."):
    result = model.predict(
        source=np.asarray(image),
        conf=float(confidence),
        imgsz=int(image_size),
        device="cpu",
        verbose=False,
    )[0]

annotated_bgr = result.plot()
annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Original image")
    st.image(image, use_container_width=True)
with col_right:
    st.subheader("Detection output")
    st.image(annotated_rgb, use_container_width=True)

records = []
if result.boxes is not None:
    for box in result.boxes:
        idx = int(box.cls.item())
        score = float(box.conf.item())
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        records.append({
            "Class": model.names.get(idx, str(idx)),
            "Confidence": round(score, 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })

st.metric("Detected objects", len(records))
if records:
    st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
else:
    st.warning("No objects exceeded the current confidence threshold. Try reducing it or choosing a clearer image.")

buffer = BytesIO()
Image.fromarray(annotated_rgb).save(buffer, format="PNG")
st.download_button(
    "Download annotated image",
    data=buffer.getvalue(),
    file_name="roadguard_prediction.png",
    mime="image/png",
)
st.divider()
st.caption("Built by Omar Sherif Fouad · NTI Computer Vision · Dataset: GeraPotHole on Roboflow Universe (CC BY 4.0)")
