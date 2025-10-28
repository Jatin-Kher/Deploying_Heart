import streamlit as st
import pandas as pd
import joblib

# ===========================
# Load model and assets
# ===========================
model = joblib.load("LR_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# ===========================
# Page Configuration
# ===========================
st.set_page_config(
    page_title="Heart Disease Detector ❤️",
    page_icon="🫀",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ===========================
# Custom CSS Styling
# ===========================
st.markdown("""
    <style>
        body {
            background-color: #f8f9fa;
        }
        .main {
            background-color: #ffffff;
            border-radius: 15px;
            padding: 2rem;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #d90429;
            text-align: center;
            font-family: 'Arial', sans-serif;
        }
        .stButton>button {
            width: 100%;
            background-color: #d90429;
            color: white;
            border: none;
            border-radius: 10px;
            height: 3em;
            font-size: 1em;
        }
        .stButton>button:hover {
            background-color: #b20321;
            color: #fff;
        }
        .success {
            background-color: #d4edda;
            color: #155724;
            border-radius: 10px;
            padding: 15px;
            text-align: center;
            font-weight: bold;
        }
        .error {
            background-color: #f8d7da;
            color: #721c24;
            border-radius: 10px;
            padding: 15px;
            text-align: center;
            font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

# ===========================
# Header
# ===========================
st.markdown("<h1>Heart Stroke Prediction by JJ 🫀</h1>", unsafe_allow_html=True)
st.markdown("### Enter your health details below to check your heart disease risk.")

st.divider()

# ===========================
# User Input Form
# ===========================
with st.form("heart_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 18, 100, 40)
        sex = st.selectbox("Sex", ['M', 'F'])
        chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
        cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    with col2:
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.slider("Max Heart Rate", 60, 220, 150)
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
        oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    submitted = st.form_submit_button("🔍 Predict Heart Disease Risk")

# ===========================
# Prediction Logic
# ===========================
if submitted:
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    # Fill in missing columns
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    # Scale the input
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)[0]

    # Display Result
    st.divider()
    if prediction == 1:
        st.markdown('<div class="error">⚠️ High Risk of Heart Disease</div>', unsafe_allow_html=True)
        st.markdown("#### 💡 Recommendation:")
        st.write("- Consult a cardiologist soon.")
        st.write("- Maintain a balanced diet and regular exercise.")
        st.write("- Avoid smoking and manage stress levels.")
    else:
        st.markdown('<div class="success">✅ Low Risk of Heart Disease</div>', unsafe_allow_html=True)
        st.markdown("#### ❤️ Keep it up!")
        st.write("- Maintain regular checkups.")
        st.write("- Continue your healthy lifestyle habits.")

# ===========================
# Footer
# ===========================
st.divider()
st.caption("Developed with ❤️ by JJ | Powered by Machine Learning")
