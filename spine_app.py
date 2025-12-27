import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load Models and Scaler ---
@st.cache_resource
def load_assets():
    try:
        scaler = joblib.load('spine_scaler.joblib')
        logreg_model = joblib.load('spine_model_logreg.joblib')
        knn_model = joblib.load('spine_model_knn.joblib')
        svm_model = joblib.load('spine_model_svm.joblib')
        return scaler, logreg_model, knn_model, svm_model
    except FileNotFoundError:
        st.error("Error: Model or scaler files not found.")
        st.error("Please ensure 'spine_scaler.joblib', 'spine_model_logreg.joblib', 'spine_model_knn.joblib', and 'spine_model_svm.joblib' are in the same directory.")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred while loading files: {e}")
        st.stop()

scaler, logreg_model, knn_model, svm_model = load_assets()

# Define the expected feature order (must match the training data)
feature_names = [
    'pelvic_incidence', 'pelvic_tilt', 'lumbar_lordosis_angle', 'sacral_slope',
    'pelvic_radius', 'degree_spondylolisthesis', 'pelvic_slope', 'direct_tilt',
    'thoracic_slope', 'cervical_tilt', 'sacrum_angle', 'scoliosis_slope'
]

# --- Streamlit App Interface ---
st.set_page_config(page_title="Spine Abnormality Classifier", layout="centered")

# Custom CSS for styling
st.markdown("""
<style>
    .stApp {
        background-color: #f0f2f6; /* Light gray background */
    }
    .main-title {
        text-align: center;
        color: #1a535c; /* Dark teal */
        font-weight: bold;
    }
    .result-normal {
        background-color: #d4edda; /* Light green */
        border: 1px solid #c3e6cb;
        color: #155724; /* Dark green */
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .result-abnormal {
        background-color: #f8d7da; /* Light red */
        border: 1px solid #f5c6cb;
        color: #721c24; /* Dark red */
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .stButton>button {
        background-color: #1a535c;
        color: white;
        font-weight: bold;
        width: 100%;
        padding: 10px 0;
    }
    .stButton>button:hover {
        background-color: #4ecdc4;
        color: #1a535c;
    }
</style>
""", unsafe_allow_html=True)

# App Title
st.markdown("<h1 class='main-title'>🩺 Spine Abnormality Classifier</h1>", unsafe_allow_html=True)
st.markdown("Use the sliders to input patient measurements and classify the spine as **Normal** or **Abnormal**.")

# --- Sidebar for User Inputs ---
st.sidebar.header("Patient Measurements")

# Create a dictionary to hold user inputs
inputs = {}

# We provide logical ranges for the sliders based on the dataset's characteristics
inputs['pelvic_incidence'] = st.sidebar.slider("Pelvic Incidence", 20.0, 130.0, 63.0, 0.1)
inputs['pelvic_tilt'] = st.sidebar.slider("Pelvic Tilt", -10.0, 50.0, 22.0, 0.1)
inputs['lumbar_lordosis_angle'] = st.sidebar.slider("Lumbar Lordosis Angle", 10.0, 130.0, 40.0, 0.1)
inputs['sacral_slope'] = st.sidebar.slider("Sacral Slope", 10.0, 100.0, 40.0, 0.1)
inputs['pelvic_radius'] = st.sidebar.slider("Pelvic Radius", 70.0, 170.0, 100.0, 0.1)
inputs['degree_spondylolisthesis'] = st.sidebar.slider("Degree of Spondylolisthesis", -15.0, 420.0, 0.0, 0.1)
inputs['pelvic_slope'] = st.sidebar.slider("Pelvic Slope", 0.0, 1.0, 0.5, 0.01)
inputs['direct_tilt'] = st.sidebar.slider("Direct Tilt", 0.0, 50.0, 12.0, 0.1)
inputs['thoracic_slope'] = st.sidebar.slider("Thoracic Slope", 0.0, 30.0, 14.0, 0.1)
inputs['cervical_tilt'] = st.sidebar.slider("Cervical Tilt", 0.0, 30.0, 15.0, 0.1)
inputs['sacrum_angle'] = st.sidebar.slider("Sacrum Angle", -40.0, 10.0, -28.0, 0.1)
inputs['scoliosis_slope'] = st.sidebar.slider("Scoliosis Slope", 0.0, 50.0, 16.0, 0.1)

# Model selection
st.sidebar.header("Choose Model")
model_choice = st.sidebar.selectbox(
    "Which model do you want to use?",
    ("Logistic Regression", "K-Nearest Neighbors (KNN)", "Support Vector Machine (SVM)")
)

# Map choice to the loaded model
model_map = {
    "Logistic Regression": logreg_model,
    "K-Nearest Neighbors (KNN)": knn_model,
    "Support Vector Machine (SVM)": svm_model
}
selected_model = model_map[model_choice]

# --- Main Page for Prediction ---

# Display the inputs in a more organized way
st.subheader("Current Input Values")
col1, col2, col3 = st.columns(3)
cols = [col1, col2, col3]
for i, (name, value) in enumerate(inputs.items()):
    with cols[i % 3]:
        st.metric(label=name, value=f"{value:.2f}")

# Prediction Button
if st.button("Classify Spine Condition"):
    # 1. Create a 2D array from inputs in the correct order
    input_list = [inputs[name] for name in feature_names]
    input_array = np.array(input_list).reshape(1, -1)
    
    # 2. Scale the input data
    input_scaled = scaler.transform(input_array)
    
    # 3. Make prediction
    prediction = selected_model.predict(input_scaled)
    probability = selected_model.predict_proba(input_scaled)[0]
    
    # 4. Display the result
    if prediction[0] == 0: # Normal
        prob_percent = probability[0] * 100
        st.markdown(f"""
        <div class="result-normal">
            <h2>Prediction: <strong>NORMAL</strong></h2>
            <p style="font-size: 1.2rem; margin-top: 10px;">Confidence: {prob_percent:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)
    else: # Abnormal
        prob_percent = probability[1] * 100
        st.markdown(f"""
        <div class="result-abnormal">
            <h2>Prediction: <strong>ABNORMAL</strong></h2>
            <p style="font-size: 1.2rem; margin-top: 10px;">Confidence: {prob_percent:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)
