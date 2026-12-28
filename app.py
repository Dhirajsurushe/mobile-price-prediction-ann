"""PhoneWorth: predict a mobile phone's price category with the tuned ANN."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf

HERE = Path(__file__).parent
CLASSES = ["Low Cost", "Medium Cost", "High Cost", "Very High Cost"]
COLORS = ["#2E9E6B", "#2878C8", "#8A55C9", "#D6456B"]

# key: (label, min, max, step, budget, mid-range, flagship)
SLIDERS = {
    "Ram_mb": ("RAM (MB)", 256, 3998, 1, 512, 2000, 3800),
    "Internal_memeory_gb": ("Storage (GB)", 2, 64, 1, 8, 32, 64),
    "Battery_power_mAh": ("Battery (mAh)", 501, 1998, 1, 800, 1300, 1900),
    "Speed_of_microprocessor": ("Processor speed (GHz)", 0.5, 3.0, 0.1, 1.0, 1.8, 2.8),
    "Cores_of_processor": ("Processor cores", 1, 8, 1, 2, 4, 8),
    "talk_time": ("Talk time (hours)", 2, 20, 1, 7, 11, 18),
    "px_height": ("Resolution height (px)", 0, 1960, 1, 300, 700, 1700),
    "Pixel_width": ("Resolution width (px)", 500, 1998, 1, 700, 1250, 1900),
    "Screen_height": ("Screen height (cm)", 5, 19, 1, 8, 12, 17),
    "Screen_weight": ("Screen width (cm)", 0, 18, 1, 3, 6, 12),
    "Primary_camera": ("Back camera (MP)", 0, 20, 1, 5, 10, 20),
    "Front_camera": ("Front camera (MP)", 0, 19, 1, 1, 5, 16),
    "Mobile_weight": ("Weight (g)", 80, 200, 1, 170, 140, 120),
    "Mobile_depth": ("Thickness (cm)", 0.1, 1.0, 0.1, 0.8, 0.5, 0.3),
}
TOGGLES = {"4G": "4G", "3G": "3G", "wifi": "Wi-Fi", "Bluetooh": "Bluetooth",
           "Dual_sim": "Dual SIM", "touch_screen": "Touchscreen"}
TABS = {
    "Performance": list(SLIDERS)[:6],
    "Display and camera": list(SLIDERS)[6:12],
    "Body and network": list(SLIDERS)[12:],
}
PRESETS = {"Budget phone": 4, "Mid-range phone": 5, "Flagship phone": 6}

st.set_page_config(page_title="PhoneWorth", page_icon="📱", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&display=swap');
html, body, h1, h2, h3, p, label, button {font-family: 'Outfit', sans-serif;}
.hero {background:#14213D; color:#fff; padding:2rem; border-radius:20px; margin-bottom:1rem;}
.hero h1 {color:#fff; font-size:2.6rem; margin:0; padding:0;}
.hero p {color:#D8E0F0; margin:.5rem 0 0;}
.tag {border:3px solid; border-radius:8px 40px 40px 8px; padding:1.2rem 1.5rem; margin-bottom:1rem;}
.tag b {display:block; font-size:2.2rem; font-weight:800;}
.bar {background:rgba(128,128,128,.18); border-radius:6px; height:12px; margin:2px 0 10px;}
.bar div {height:12px; border-radius:6px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(HERE / "mobile_price_ann_tuned.keras")
    scaler = joblib.load(HERE / "scaler.pkl")
    return model, scaler


try:
    model, scaler = load_artifacts()
except Exception as error:
    st.error("Could not load the model. Keep mobile_price_ann_tuned.keras and "
             f"scaler.pkl in the same folder as app.py. Details: {error}")
    st.stop()


def predict(frame):
    """Return class probabilities for each row of a DataFrame."""
    ordered = frame[list(scaler.feature_names_in_)]
    return model.predict(scaler.transform(ordered), verbose=0)


def apply_preset(column):
    for key, values in SLIDERS.items():
        st.session_state[key] = values[column]
    for key in TOGGLES:
        st.session_state[key] = column > 4 or key in ("3G", "Dual_sim", "Bluetooh")
    st.session_state.pop("result", None)


if "Ram_mb" not in st.session_state:
    apply_preset(5)
st.session_state.setdefault("saved", [])

st.markdown('<div class="hero"><h1>📱 PhoneWorth</h1>'
            "<p>Tell us the specifications and see which price category the phone belongs to.</p></div>",
            unsafe_allow_html=True)

single, compare, bulk = st.tabs(["Check a phone", "Compare saved phones", "Check many phones"])

with single:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.write("Start with an example, then change anything you like.")
        for col, (name, index) in zip(st.columns(3), PRESETS.items()):
            col.button(name, on_click=apply_preset, args=(index,))

        for tab, (title, keys) in zip(st.tabs(list(TABS)), TABS.items()):
            with tab:
                cols = st.columns(2)
                for i, key in enumerate(keys):
                    label, low, high, step = SLIDERS[key][:4]
                    cols[i % 2].slider(label, low, high, step=step, key=key)
                if title == "Body and network":
                    cols = st.columns(3)
                    for i, (key, label) in enumerate(TOGGLES.items()):
                        cols[i % 3].toggle(label, key=key)

    specs = {key: st.session_state[key] for key in SLIDERS}
    specs.update({key: int(st.session_state[key]) for key in TOGGLES})

    with right:
        phone_name = st.text_input("Phone name", "My phone")
        if st.button("Predict price category", type="primary"):
            st.session_state.result = (specs, predict(pd.DataFrame([specs]))[0])

        if "result" not in st.session_state:
            st.info("Your result will appear here.")
        else:
            used, probs = st.session_state.result
            best = int(probs.argmax())
            if used != specs:
                st.warning("You changed the specifications. Predict again to update.")
            st.markdown(f'<div class="tag" style="border-color:{COLORS[best]}">{CLASSES[best]}'
                        f"<b>{probs[best]:.1%} confidence</b></div>", unsafe_allow_html=True)
            for name, p, color in zip(CLASSES, probs, COLORS):
                st.markdown(f'{name}: {p:.1%}<div class="bar"><div style="width:{p * 100:.1f}%;'
                            f'background:{color}"></div></div>', unsafe_allow_html=True)

            # What-if: try more RAM and see whether the category changes
            higher = [r for r in (1024, 2048, 3072, 3998) if r > used["Ram_mb"]]
            if higher:
                trials = pd.DataFrame([{**used, "Ram_mb": r} for r in higher])
                with st.expander("What if it had more RAM?"):
                    for ram, row in zip(higher, predict(trials)):
                        st.write(f"{ram} MB: **{CLASSES[int(row.argmax())]}**")

            if used == specs and st.button("Save to compare"):
                st.session_state.saved.append({
                    "Phone": phone_name, "Category": CLASSES[best],
                    "Confidence (%)": round(float(probs[best]) * 100, 1),
                    **{SLIDERS.get(k, (TOGGLES.get(k),))[0]: v for k, v in used.items()},
                })
                st.success(f"Saved {phone_name}.")

with compare:
    if not st.session_state.saved:
        st.info("Predict a phone and press Save to compare.")
    else:
        table = pd.DataFrame(st.session_state.saved)
        st.dataframe(table, hide_index=True)
        st.download_button("Download comparison", table.to_csv(index=False),
                           "comparison.csv", "text/csv")
        st.button("Clear saved phones", on_click=st.session_state.saved.clear)

with bulk:
    columns = list(scaler.feature_names_in_)
    st.write("Upload a CSV with one phone per row. Use 1 for yes and 0 for no.")
    st.download_button("Download blank template", ",".join(columns) + "\n",
                       "template.csv", "text/csv")
    upload = st.file_uploader("Your CSV file", type="csv")
    if upload:
        try:
            data = pd.read_csv(upload)
            missing = [c for c in columns if c not in data.columns]
            if missing:
                st.error("Add these columns: " + ", ".join(missing))
            elif data.empty or data[columns].isna().any().any():
                st.error("Fill in every value, with at least one phone.")
            else:
                probs = predict(data)
                data.insert(0, "Predicted category", [CLASSES[i] for i in probs.argmax(axis=1)])
                data.insert(1, "Confidence (%)", (probs.max(axis=1) * 100).round(1))
                st.dataframe(data, hide_index=True)
                st.download_button("Download results", data.to_csv(index=False),
                                   "predictions.csv", "text/csv")
        except (ValueError, UnicodeDecodeError) as error:
            st.error(f"Could not read this file. Use numbers only in the specification columns. ({error})")
