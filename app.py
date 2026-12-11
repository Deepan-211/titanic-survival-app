import joblib
import pandas as pd
import streamlit as st

# Must match the column order used in train_model.py
FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    """Load the saved model once, not on every click."""
    return joblib.load("model.joblib")


st.title("🚢 Would this passenger have survived?")
st.write("An educational model trained on the Titanic passenger list.")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2,
                          help="1 = first class, 3 = third class")
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
with col2:
    age = st.slider("Age", 1, 80, 30)
    fare = st.slider("Fare paid (£)", 0, 500, 30)

if st.button("Predict", type="primary"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Run `python train_model.py` first.")
        st.stop()
    except Exception:
        st.error("The model could not be loaded. Please try again later.")
        st.stop()

    if not (1 <= age <= 80) or not (0 <= fare <= 500):
        st.warning("Please choose an age between 1 and 80 and a fare between 0 and 500.")
        st.stop()

    row = pd.DataFrame([[pclass, 1 if sex == "female" else 0, age, fare]],
                       columns=FEATURES)
    chance = model.predict_proba(row)[0][1]

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))
    if chance >= 0.5:
        st.success("The model predicts this passenger would likely have survived.")
    else:
        st.info("The model predicts this passenger would likely not have survived.")

st.caption(
    "About this model: a decision tree (max depth 4) trained on 714 Titanic "
    "passengers using class, sex, age and fare. It scored about 80% on unseen test "
    "data. This is a learning exercise about a historical dataset, not advice. "
    "No personal data is collected."
)
