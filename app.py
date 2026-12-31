from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from huggingface_hub import hf_hub_download

SPACE_REPO_ID = "Memolarousse/conways-reverse-game-of-life-cnn"
MODEL_FILENAME = "cnn_delta1.keras"

st.set_page_config(page_title="Reverse Game of Life - CNN", layout="wide")
st.title("Conway's Reverse Game of Life (delta = 1)")
st.caption("25x25 başlangıç durumu tahmini – cnn_delta1.keras (Hugging Face Space)")


@st.cache_resource(show_spinner="Model Hugging Face Space'ten indiriliyor...")
def load_model():
    local_path = Path(MODEL_FILENAME)
    if not local_path.exists():
        downloaded_path = hf_hub_download(
            repo_id=SPACE_REPO_ID,
            filename=MODEL_FILENAME,
            repo_type="space",
        )
        local_path = Path(downloaded_path)
    return tf.keras.models.load_model(local_path, compile=False)


model = load_model()

mode = st.radio(
    "Girdi kaynağı",
    ["Rastgele 25x25 tahta", "625 değerlik metin/CSV"],
    horizontal=True,
)

if mode == "Rastgele 25x25 tahta":
    density = st.slider("Canlı hücre yoğunluğu", 0.05, 0.80, 0.30, 0.05)
    if st.button("Yeni tahta üret"):
        st.session_state["board"] = (np.random.rand(25, 25) < density).astype(np.float32)
    board = st.session_state.get(
        "board", (np.random.rand(25, 25) < 0.30).astype(np.float32)
    )
else:
    raw = st.text_area("Virgülle ayrılmış 625 adet 0/1 değeri girin")
    board = None
    if raw.strip():
        vals = [float(x.strip()) for x in raw.split(",") if x.strip() != ""]
        if len(vals) == 625:
            board = np.array(vals, dtype=np.float32).reshape(25, 25)
        else:
            st.warning(f"{len(vals)} değer girildi; 625 gerekli.")

if board is not None:
    x_in = board.reshape(1, 25, 25, 1)
    probs = model.predict(x_in, verbose=0).reshape(25, 25)
    thresh = st.slider("Eşik değeri", 0.1, 0.9, 0.5, 0.05)
    pred = (probs > thresh).astype(int)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stop (Girdi)")
        st.image(board, clamp=True, use_container_width=True)
    with col2:
        st.subheader("Start Tahmini (Çıktı)")
        st.image(pred.astype(np.float32), clamp=True, use_container_width=True)
