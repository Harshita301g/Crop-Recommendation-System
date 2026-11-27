"""Web app.  Run from the project root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config
from src.predict import load_model, recommend

st.set_page_config(page_title="Crop Recommendation", page_icon="🌾")
st.title("🌾 Crop Recommendation System")
st.write("Enter your soil and weather conditions and the model recommends the best crop to grow.")


@st.cache_resource
def get_model():
    return load_model()


try:
    bundle = get_model()
except Exception as e:
    st.error(f"Model not found. Train it first with `python -m src.train`.\n\n{e}")
    st.stop()

st.sidebar.header("Soil and weather")
values = {}
for f in config.FEATURES:
    lo, hi, default = config.RANGES[f]
    step = 1 if isinstance(lo, int) else 0.1
    values[f] = st.sidebar.slider(f"{f} ({config.UNITS[f]})", lo, hi, default, step=step)

results = recommend(bundle, values, top_k=5)
best_crop, best_p = results[0]
st.success(f"Recommended crop: **{best_crop.title()}**  (confidence {best_p * 100:.1f}%)")

st.subheader("Top 5 suggestions")
st.bar_chart(pd.DataFrame({"probability": [p for _, p in results]},
                          index=[c.title() for c, _ in results]))
st.caption(f"Model: {bundle['name']} - test accuracy {bundle['test_accuracy'] * 100:.1f}%")
