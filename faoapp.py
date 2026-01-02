import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
MODEL_PATH = "runs/detect/train2/weights/best.pt"
CONFIDENCE_THRESHOLD = 0.10   # LOWERED for small / tree fruits
IMAGE_SIZE = 1024             # Better for small objects

# --------------------------------------------------
# LOAD MODEL (cached)
# --------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------
st.set_page_config(page_title="Fruit Object Detection", layout="centered")

st.title("🍊🍎🍌 Fruit Object Detection App")
st.write("Detect **banana, orange, and apple** from uploaded images")

uploaded_file = st.file_uploader(
    "Upload an image (JPG / JPEG / PNG)",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------------------------
# PROCESS IMAGE
# --------------------------------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file)

    # FIX: Ensure RGB format
    if image.mode != "RGB":
        image = image.convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Save image temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        temp_image_path = tmp.name

    # --------------------------------------------------
    # YOLO PREDICTION
    # --------------------------------------------------
    with st.spinner("Running fruit detection..."):
        results = model.predict(
            source=temp_image_path,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=IMAGE_SIZE
        )

    result = results[0]

    # --------------------------------------------------
    # DISPLAY RESULT IMAGE
    # --------------------------------------------------
    result_img = result.plot()
    st.image(result_img, caption="Detected Fruits", use_container_width=True)

    # --------------------------------------------------
    # SHOW DETAILED DETECTIONS
    # --------------------------------------------------
    st.subheader("Detection Results")

    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            st.write(
                f"🟢 **{class_name.upper()}** "
                f"(confidence: {confidence:.2f})"
            )
    else:
        st.error(
            "❌ No fruits detected.\n\n"
            "Possible reasons:\n"
            "- Orchard / tree images not present in training data\n"
            "- Fruits are small and partially occluded\n"
            "- Color similarity with background\n\n"
            "**Note:** These fruits are oranges, but the model has not "
            "learned tree-based orange patterns."
        )

    # Cleanup
    os.remove(temp_image_path)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")

