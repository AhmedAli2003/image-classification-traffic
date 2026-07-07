"""Streamlit app: upload traffic sign images, get real-time ResNet50 predictions."""

import streamlit as st
import torch
from PIL import Image

from common import CHECKPOINT_PATH, get_eval_transform, load_checkpoint

st.set_page_config(page_title="Traffic Sign Classifier", page_icon="🚦", layout="wide")


@st.cache_resource
def get_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, checkpoint = load_checkpoint(CHECKPOINT_PATH, device)
    return model, checkpoint, device


st.title("🚦 German Traffic Sign Classifier")
st.write("ResNet50 trained from scratch on GTSRB (43 classes). Upload images to classify them.")

if not CHECKPOINT_PATH.exists():
    st.error(
        f"Model checkpoint not found at `{CHECKPOINT_PATH}`. "
        "Train the model first: `python train.py`"
    )
    st.stop()

model, checkpoint, device = get_model()
class_names = checkpoint["class_names"]
transform = get_eval_transform()

with st.sidebar:
    st.header("Model info")
    st.metric("Validation accuracy", f"{checkpoint['val_acc'] * 100:.2f}%")
    st.metric("Best epoch", checkpoint["epoch"])
    st.metric("Device", device.upper())
    st.caption("Architecture: ResNet50 (no pretrained weights) · input 64×64")

uploads = st.file_uploader(
    "Upload traffic sign images (jpg/png)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

for upload in uploads or []:
    try:
        image = Image.open(upload).convert("RGB")
    except Exception:
        st.warning(f"Could not read `{upload.name}` — not a valid image file.")
        continue
    with torch.no_grad():
        logits = model(transform(image).unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
    top5 = torch.topk(probs, 5)

    col_img, col_pred = st.columns([1, 2])
    with col_img:
        st.image(image, caption=upload.name, width=200)
    with col_pred:
        best_id = top5.indices[0].item()
        st.subheader(f"{class_names[best_id]}")
        st.write(f"Confidence: **{top5.values[0].item() * 100:.1f}%**")
        st.write("Top-5 probabilities:")
        for prob, class_id in zip(top5.values.tolist(), top5.indices.tolist()):
            st.progress(prob, text=f"{class_names[class_id]} — {prob * 100:.1f}%")
    st.divider()
