from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
from PIL import Image
import streamlit as st


# Configure project paths and add the model bundle to the import path
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_BUNDLE = PROJECT_ROOT / "model_bundle"
MODEL_PATH = MODEL_BUNDLE / "best.pt"

if str(MODEL_BUNDLE) not in sys.path:
    sys.path.insert(0, str(MODEL_BUNDLE))

from validate_attention import load_model


# Supported waste categories
CLASS_NAMES = [
    "BIODEGRADABLE",
    "CARDBOARD",
    "GLASS",
    "METAL",
    "PAPER",
    "PLASTIC",
]


# Configure the Streamlit page and apply custom CSS
st.set_page_config(
    page_title="Smart Waste Detection",
    page_icon="♻️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: mintcream;
    }

    .block-container {
        max-width: 1400px;
        padding-top: 25px;
    }

    .hero {
        padding: 24px 29px;
        margin-bottom: 19px;
        color: white;
        background: linear-gradient(to right, darkgreen, seagreen);
        border-radius: 18px;
        box-shadow: 0 10px 25px rgba(6, 78, 59, 0.16);
    }

    .hero h1 {
        margin: 0;
        color: white;
        font-size: 32px;
    }

    .hero p {
        margin: 6px 0 0;
        color: honeydew;
    }

    .category-row {
        margin: 6px 0 19px;
    }

    .chip {
        display: inline-block;
        padding: 6px 10px;
        margin: 3px 4px 3px 0;
        color: darkslategray;
        background: honeydew;
        border: 1px solid lightgreen;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
    }

    div[data-testid="stMetric"] {
        padding: 13px;
        background: white;
        border: 1px solid gainsboro;
        border-radius: 14px;
    }

    div.stButton > button {
        width: 100%;
        color: white;
        background: seagreen;
        border: 0;
        font-weight: 700;
    }

    div.stButton > button:hover {
        background: darkgreen;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Cache the loaded model across Streamlit reruns
@st.cache_resource(show_spinner="Loading YOLOv8s + CBAM model...")
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return load_model("cbam")


# Run prediction and return the annotated image, detections, and prediction latency
def run_prediction(image: Image.Image, confidence: float):
    model = get_model()
    rgb_image = image.convert("RGB")

    # Measure CPU prediction latency, including preprocessing and postprocessing
    start = perf_counter()
    result = model.predict(
        source=rgb_image,
        conf=float(confidence),
        imgsz=416,
        iou=0.7,
        device="cpu",
        verbose=False,
    )[0]
    inference_ms = (perf_counter() - start) * 1000

    detections = []
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        for xyxy, score, class_id in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.cls.cpu().tolist(),
        ):
            class_id = int(class_id)
            if isinstance(result.names, dict):
                class_name = result.names.get(class_id, f"CLASS {class_id}")
            else:
                class_name = result.names[class_id]
            detections.append(
                {
                    "Class ID": class_id,
                    "Class": str(class_name).title(),
                    "Confidence": round(float(score), 4),
                    "Bounding box (x1, y1, x2, y2)": [
                        round(float(value), 1) for value in xyxy
                    ],
                }
            )

        # Convert the Ultralytics BGR output to an RGB PIL image
        plotted_bgr = result.plot()
        annotated = Image.fromarray(plotted_bgr[:, :, ::-1])
    else:
        annotated = rgb_image

    return annotated, detections, inference_ms


# Render the header banner and category chips
st.markdown(
    """
    <section class="hero">
        <h1>♻️ Smart Waste Detection</h1>
        <p>Multi-class object detection using YOLOv8s with SPPF-CBAM attention</p>
    </section>
    """,
    unsafe_allow_html=True,
)

chips = ""

for name in CLASS_NAMES:
    chips += f'<span class="chip">{name.title()}</span>'

st.markdown(
    f'<div class="category-row">{chips}</div>',
    unsafe_allow_html=True,
)

# Configure the confidence threshold in the sidebar
with st.sidebar:
    st.header("Detection settings")
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Lower values show more predictions; higher values keep only stronger predictions.",
    )
    st.caption("Input size: 416 x 416 | IoU threshold: 0.70 | Device: CPU")
    st.divider()
    st.info("Upload a JPG, JPEG, PNG or WEBP image, then select Detect objects.")

# Upload an input image
uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is None:
    st.info("Upload an image to begin detection.")
    st.stop()

input_image = Image.open(uploaded_file).convert("RGB")
left, right = st.columns(2, gap="large")

with left:
    st.subheader("Uploaded image")
    st.image(input_image, use_container_width=True)

detect_clicked = st.button("Detect objects", type="primary")

# Wait for the user to click the button before running prediction
if not detect_clicked:
    with right:
        st.subheader("Detection result")
        st.info("Select Detect objects to run the model.")
    st.stop()

try:
    with st.spinner("Running waste detection..."):
        annotated_image, detections, inference_ms = run_prediction(
            input_image,
            confidence,
        )
except Exception as error:
    st.error(f"The model could not run: {error}")
    st.stop()

with right:
    st.subheader("Detection result")
    st.image(annotated_image, use_container_width=True)

# Count detections by category and display summary metrics
st.subheader("Detection summary")
counts = {name: 0 for name in CLASS_NAMES}
for detection in detections:
    key = detection["Class"].upper()
    if key in counts:
        counts[key] += 1

metric_columns = st.columns(7)
metric_columns[0].metric("Total objects", len(detections))
for column, class_name in zip(metric_columns[1:], CLASS_NAMES):
    column.metric(class_name.title(), counts[class_name])

performance_columns = st.columns(3)

performance_columns[0].metric(
    "Prediction time",
    f"{inference_ms:.1f} ms",
)

if inference_ms > 0:
    fps_text = f"{1000 / inference_ms:.1f}"
else:
    fps_text = "N/A"

performance_columns[1].metric("Estimated FPS", fps_text)
performance_columns[2].metric(
    "Confidence threshold",
    f"{confidence:.2f}",
)

# Display the bounding-box table when detections are found
if detections:
    st.subheader("Detected objects")
    st.dataframe(
        pd.DataFrame(detections),
        hide_index=True,
        use_container_width=True,
    )
    st.success(f"Detection complete: {len(detections)} object(s) detected.")
else:
    st.warning("No objects were detected at the selected confidence threshold.")

st.caption("AIT202 Deep Learning Group Project | Smart Waste Detection System")