"""Streamlit app: predict a mobile phone's price range with the tuned ANN."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf

HERE = Path(__file__).parent
CLASSES = ["Low Cost", "Medium Cost", "High Cost", "Very High Cost"]

st.set_page_config(page_title="Mobile Price Predictor", page_icon="📱", layout="wide")


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(HERE / "mobile_price_ann_tuned.keras")
    scaler = joblib.load(HERE / "scaler.pkl")
    return model, scaler


model, scaler = load_artifacts()
st.title("📱 Mobile Price Range Predictor")
st.caption("Enter all 20 specifications, then click Predict.")
specs = {}


def number(col, label, default, low, high, step=1):
    return col.slider(label, low, high, default, step)


with st.form("specs"):
    c1, c2, c3 = st.columns(3)
    c1.subheader("Performance & power")
    specs["Ram_mb"] = number(c1, "RAM (MB)", 2000, 256, 3998)
    specs["Internal_memeory_gb"] = number(c1, "Internal storage (GB)", 32, 2, 64)
    specs["Battery_power_mAh"] = number(c1, "Battery (mAh)", 1200, 501, 1998)
    specs["Speed_of_microprocessor"] = number(c1, "Processor speed (GHz)", 1.5, 0.5, 3.0, 0.1)
    specs["Cores_of_processor"] = number(c1, "Processor cores", 4, 1, 8)
    specs["talk_time"] = number(c1, "Talk time (hours)", 11, 2, 20)

    c2.subheader("Display & camera")
    specs["px_height"] = number(c2, "Pixel resolution height", 600, 0, 1960)
    specs["Pixel_width"] = number(c2, "Pixel resolution width", 1250, 500, 1998)
    specs["Screen_height"] = number(c2, "Screen height (cm)", 12, 5, 19)
    specs["Screen_weight"] = number(c2, "Screen width (cm)", 5, 0, 18)
    specs["Primary_camera"] = number(c2, "Primary camera (MP)", 10, 0, 20)
    specs["Front_camera"] = number(c2, "Front camera (MP)", 4, 0, 19)

    c3.subheader("Body & connectivity")
    specs["Mobile_weight"] = number(c3, "Weight (g)", 140, 80, 200)
    specs["Mobile_depth"] = number(c3, "Depth (cm)", 0.5, 0.1, 1.0, 0.1)
    for key, label in [("4G", "4G"), ("3G", "3G"), ("wifi", "Wi-Fi"), ("Bluetooh", "Bluetooth"),
                       ("Dual_sim", "Dual SIM"), ("touch_screen", "Touchscreen")]:
        specs[key] = int(c3.toggle(label, value=True))

    submitted = st.form_submit_button("Predict Price Range", type="primary")

if submitted:
    row = pd.DataFrame([specs])[list(scaler.feature_names_in_)]
    probs = model.predict(scaler.transform(row), verbose=0)[0]
    best = int(probs.argmax())
    st.success(f"Predicted category: **{CLASSES[best]}** ({probs[best]:.1%} confidence)")

    table = pd.DataFrame({"Category": CLASSES, "Probability (%)": (probs * 100).round(2)})
    left, right = st.columns([2, 1])
    left.bar_chart(table, x="Category", y="Probability (%)", sort=False)
    right.dataframe(table, hide_index=True)
