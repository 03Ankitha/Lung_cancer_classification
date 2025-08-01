import streamlit as st
import joblib
from PIL import Image
import numpy as np
import os
import sys
import pandas as pd
import plotly.express as px
from streamlit_lottie import st_lottie
import re

# Function to load Lottie animation
def load_lottie_url(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# Function to display Lottie animation
def lottie_animation():
    st.title("Lottie Animation")
    
    lottie_url = "https://assets10.lottiefiles.com/packages/lf20_hxxwcbkn.json"  # Replace with any animation URL
    animation = load_lottie_url(lottie_url)
    
    if animation:
        st_lottie(animation, speed=1, width=600, height=600)

st.set_page_config(layout="wide")


# Function to set background, animations, and custom styles
def set_background():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap');
        body {
            background-color: #1e1e1e;
            color: white;
            font-family: 'Poppins', sans-serif;
        }
        .stApp {
            background-color: #2e2e2e;
            animation: fadeIn 1s ease-in-out;
        }
        .stButton>button {
            background-color: #484848;
            color: white;
            border-radius: 8px;
            transition: background-color 0.3s ease;
        }
        .stButton>button:hover {
            background-color: #676767;
        }
        .stTextInput>div>div>input {
            background-color: #484848;
            color: white;
        }
        .stSidebar {
            background-color: #2c2c2c;

         }

        .floating-text {
            animation: floatText 5s ease-in-out infinite;
        }
        @keyframes floatText {
            0% { transform: translateY(0); }
            50% { transform: translateY(-15px); }
            100% { transform: translateY(0); }
        }

        .fade-in {
            animation: fadeIn 3s ease-out forwards;
        }
        
        .card {
            background-color: #2e2e2e;
            border-radius: 10px;
            box-shadow: 0px 10px 20px rgba(0, 0, 0, 0.3);
            overflow: hidden;
            width: 100%;
            margin: 20px 0;
        }
        .card-img {
            width: 100%;
            height: auto;
        }
        .card-body {
            padding: 20px;
        }
        .card h2 {
            color: #f39c12;
        }
        
        
        @keyframes fadeIn {
            0% { opacity: 0; }
            100% { opacity: 1; }
        }
        </style>
        """,
        unsafe_allow_html=True
    )

# Load the machine learning model
MODEL_PATH = 'lung_cancer_app/lung_cancer_rf_model.pkl'
model = joblib.load(MODEL_PATH)
# Label mapping
label_map = {
    0: 'Adenocarcinoma',
    1: 'Large Cell Carcinoma',
    2: 'Normal',
    3: 'Squamous Cell Carcinoma'
}

# Function to preprocess image
def preprocess_image(img):
    img = img.resize((64, 64))  # Resize to match training input
    img_array = np.array(img.convert('L'))  # Convert to grayscale
    img_array = img_array.flatten()  # Flatten to 1D
    return img_array.reshape(1, -1)  # No normalization


# Function to predict
def predict_image(img):
    features = preprocess_image(img)
    prediction = model.predict(features)[0]
    return label_map.get(prediction, "Unknown")
    
def validate_login(username, password):
    # Username validation: length should be between 3-20 and no special characters except underscore
    username_pattern = r'^[a-zA-Z0-9_]{3,20}$'
    if not re.match(username_pattern, username):
        st.error("Username must be between 3 and 20 characters and contain only letters, numbers, or underscores.")
        return False

    # Password validation: should contain at least one uppercase, one lowercase, one number, and one special character
    password_pattern = r'^(?=.*[A-Za-z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]{8,}$'
    if not re.match(password_pattern, password):
        st.error("Password must be at least 8 characters long and contain at least one uppercase letter, one number, and one special character.")
        return False

    return True

# Function for login page
def login():
    st.title('Login Page')
    username = st.text_input('Username', help='Enter your username to login')
    password = st.text_input('Password', type='password', help='Enter your password')
    
    if st.button('Login'):
        if username and password:
            # If both username and password are provided, login is successful
            st.session_state.logged_in = True
            st.session_state.username = username
            st.session_state.password = password  # Optionally store the password (not recommended in production)
            st.success(f'Welcome, {username}! You are now logged in.')
            st.rerun()  # Refresh to update the app state
        else:
            st.error('Both username and password are required to log in.')

# Function to handle logout
def logout():
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = None
        st.success("You have been logged out.")

# Home page
def home():
    st.markdown('<p class="big-font">Lung Cancer Detection System</p>', unsafe_allow_html=True)
    st.markdown('<p class="quote">"Early detection saves lives."</p>', unsafe_allow_html=True)

    img_path = "lung.jpg"
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
    else:
        st.error(f"Cannot find image at `{img_path}`.")

# About page
def about():
    st.title('About Page')
    st.write("""
        This application uses machine learning to detect lung cancer based on CT scan images.
        The model has been trained using a Random Forest classifier and is able to predict
        whether a CT scan shows lung cancer or not.
    """)
    

# Upload page
def upload():
    st.title("📤 Upload & Predict")
    uploaded_file = st.file_uploader("Drop a CT scan image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(img, caption="Your scan", use_container_width=True)
        
        with col2:
            if st.button("Predict"):
                label = predict_image(img)
                st.success(f"🧬 Prediction: **{label}**")

# Model performance graph (optional, you can add this if you'd like)
def model_performance():
    # Sample data for model accuracy
    data = {'Model': ['Random Forest', 'VGG16', 'ResNet50'], 'Accuracy': [85.5, 83, 87.2]}
    df = pd.DataFrame(data)

    fig = px.bar(df, x='Model', y='Accuracy', color='Accuracy', title="Model Performance")
    st.plotly_chart(fig)

# Main function to handle navigation between pages
def main():
    # Set background styles
    set_background()

    # Check if the user is logged in
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

    # --- Option menu code ---
    from streamlit_option_menu import option_menu

    if st.session_state.logged_in:
        selected = option_menu(
            menu_title=None,
            options=["Home", "About", "Upload"],
            icons=["house", "info-circle", "cloud-upload"],
            default_index=0,
            orientation="horizontal",
        )
        
        # Show logout button in the sidebar
        logout()
    else:
        selected = option_menu(
            menu_title=None,
            options=["Login"],
            icons=["box-arrow-in-right"],
            default_index=0,
            orientation="horizontal",
        )

    # --- Navigation Logic ---
    if selected == "Login" and not st.session_state.logged_in:
        login()
    elif selected == "Home":
        home()
    elif selected == "About":
        about()
    elif selected == "Upload":
        upload()

   

if __name__ == '__main__':
    main()
