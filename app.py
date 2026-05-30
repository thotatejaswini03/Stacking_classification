import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ============================================================
# LOAD MODEL AND SCALER
# ============================================================

model = pickle.load(
    open("models/stacking_classifier.pkl", "rb")
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.stButton > button {
    width: 100%;
    height: 3rem;
    font-size: 18px;
    font-weight: bold;
    border-radius: 10px;
}

[data-testid="stMetric"] {
    background-color: #1f2937;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <h1 style='text-align:center;color:#ff4b4b;'>
        ❤️ Heart Disease Prediction System
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <h4 style='text-align:center;color:gray;'>
        Stacking Classification Model
    </h4>
    """,
    unsafe_allow_html=True
)

st.divider()

# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("📝 Patient Information")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=50
    )

    sex = st.selectbox(
        "Sex",
        [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        min_value=50,
        max_value=250,
        value=120
    )

    chol = st.number_input(
        "Cholesterol",
        min_value=100,
        max_value=700,
        value=200
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        [0, 1]
    )

    restecg = st.selectbox(
        "Resting ECG",
        [0, 1, 2]
    )

with col2:

    thalach = st.number_input(
        "Maximum Heart Rate Achieved",
        min_value=50,
        max_value=250,
        value=150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        [0, 1]
    )

    oldpeak = st.number_input(
        "Oldpeak",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "Slope",
        [0, 1, 2]
    )

    ca = st.selectbox(
        "Number of Major Vessels (ca)",
        [0, 1, 2, 3, 4]
    )

    thal = st.selectbox(
        "Thal",
        [0, 1, 2, 3]
    )

st.write("")

# ============================================================
# PREDICTION
# ============================================================

if st.button("🔍 Predict Heart Disease"):

    features = np.array([
        [
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]
    ])

    scaled_features = scaler.transform(features)

    prediction = model.predict(
        scaled_features
    )[0]

    probability = model.predict_proba(
        scaled_features
    )[0]

    healthy_prob = probability[0] * 100
    disease_prob = probability[1] * 100

    st.divider()

    # ========================================================
    # RESULT
    # ========================================================

    if prediction == 1:
        st.error(
            f"⚠️ Heart Disease Detected\n\nConfidence: {disease_prob:.2f}%"
        )
    else:
        st.success(
            f"✅ No Heart Disease Detected\n\nConfidence: {healthy_prob:.2f}%"
        )

    # ========================================================
    # KPI METRICS
    # ========================================================

    st.subheader("📊 Prediction Summary")

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "Prediction",
            "Disease" if prediction == 1 else "Healthy"
        )

    with m2:
        st.metric(
            "Confidence",
            f"{max(probability)*100:.2f}%"
        )

    with m3:

        if disease_prob >= 70:
            risk = "High"
        elif disease_prob >= 40:
            risk = "Medium"
        else:
            risk = "Low"

        st.metric(
            "Risk Level",
            risk
        )

    st.divider()

    # ========================================================
    # RISK METER
    # ========================================================

    st.subheader("❤️ Heart Disease Risk Meter")

    st.progress(int(disease_prob))

    st.write(
        f"Current Risk Score: **{disease_prob:.2f}%**"
    )

    if disease_prob >= 70:
        st.error("🔴 High Risk")
    elif disease_prob >= 40:
        st.warning("🟠 Medium Risk")
    else:
        st.success("🟢 Low Risk")

    st.divider()

    # ========================================================
    # PROBABILITY BREAKDOWN
    # ========================================================

    st.subheader("📈 Probability Breakdown")

    left, right = st.columns(2)

    with left:

        st.write(
            f"✅ Healthy Probability: {healthy_prob:.2f}%"
        )

        st.progress(
            int(healthy_prob)
        )

    with right:

        st.write(
            f"⚠️ Disease Probability: {disease_prob:.2f}%"
        )

        st.progress(
            int(disease_prob)
        )

    st.divider()

    # ========================================================
    # PATIENT SUMMARY
    # ========================================================

    st.subheader("📋 Patient Information Summary")

    summary_df = pd.DataFrame({
        "Feature": [
            "Age",
            "Sex",
            "Chest Pain Type",
            "Resting Blood Pressure",
            "Cholesterol",
            "Fasting Blood Sugar",
            "Rest ECG",
            "Maximum Heart Rate",
            "Exercise Induced Angina",
            "Oldpeak",
            "Slope",
            "CA",
            "Thal"
        ],
        "Value": [
            age,
            "Male" if sex == 1 else "Female",
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]
    })

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )