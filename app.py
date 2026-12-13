import streamlit as st
from ultralytics import YOLO
from supabase import create_client
from PIL import Image
import numpy as np
from pathlib import Path
import pandas as pd
from datetime import datetime
import hashlib
import io
import base64
import textwrap
import streamlit.components.v1 as components
# ---------------- HEATMAP GENERATOR ----------------

def generate_heatmap(image, boxes):

    original = np.array(image).astype(np.float32)

    height, width = original.shape[:2]

    heat = np.zeros((height, width), dtype=np.float32)

    y_grid, x_grid = np.mgrid[0:height, 0:width]

    for box in boxes:

        x1, y1, x2, y2 = map(int, box)

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        sigma_x = max((x2 - x1) / 3, 1)
        sigma_y = max((y2 - y1) / 3, 1)

        gaussian = np.exp(
            -(
                ((x_grid - cx) ** 2 / (2 * sigma_x ** 2))
                +
                ((y_grid - cy) ** 2 / (2 * sigma_y ** 2))
            )
        )

        heat = np.maximum(heat, gaussian)

    red = heat * 255
    green = np.clip((heat - 0.35) / 0.65, 0, 1) * 200
    blue = np.zeros_like(heat)

    coloured = np.stack([red, green, blue], axis=-1)

    alpha = (heat * 0.55)[..., None]

    overlay = original * (1 - alpha) + coloured * alpha

    return Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    )

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Thermal Rescue",
    page_icon="🚨",
    layout="wide"
)
# Supabase database connection (session-safe)
if "supabase" not in st.session_state:
    st.session_state.supabase = create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )

supabase = st.session_state.supabase
# ---------------- CUSTOM DESIGN ----------------
# ---------------- GLOBAL CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* GLOBAL BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #101713, #19231D, #0B110E);
    color: #E8E9DF;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111A14, #1C281E);
    border-right: 1px solid #394735;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2 {
    color: #E6A23C;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #C4CCBD;
}

/* HEADINGS */
h1, h2, h3 {
    color: #F0EBDD;
    font-weight: 700;
}

p, label {
    color: #C5CCBF;
}

/* METRIC CARDS */
.metric-card {
    background: linear-gradient(145deg, #263329, #18221B);
    padding: 23px;
    border-radius: 8px;
    border: 1px solid #465641;
    border-left: 4px solid #D89432;
    margin-bottom: 16px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.25);
    transition: 0.25s ease;
}

.metric-card:hover {
    border-left-color: #F5B94F;
    transform: translateY(-3px);
}

.metric-title {
    color: #B7C1AE;
    font-size: 14px;
}

.metric-value {
    color: #F0B34D;
    font-size: 30px;
    font-weight: 800;
}

.hero {
    background: #19231D !important;
    padding: 32px;
    border-radius: 10px;
    border: 1px solid #465641 !important;
    margin-bottom: 25px;
    box-shadow: none !important;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 35px;
}

.hero p {
    color: #D1D8C9;
}

/* BUTTONS */
/* BUTTONS - INDIAN TRICOLOUR */

.stButton button {
    background: linear-gradient(
        100deg,
        #E58A27 0%,
        #F2E9D8 50%,
        #52764C 100%
    ) !important;

    color: #182018 !important;
    border: 1px solid #B7A77E !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    transition: 0.25s ease;
}

.stButton button:hover {
    filter: brightness(1.08);
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.25);
}

/* INPUT FIELDS */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #202C23;
    color: #F1F1E8;
    border: 1px solid #52604D;
    border-radius: 6px;
}


/* ===== CLEAN FILE UPLOADER ===== */

[data-testid="stFileUploader"] {
    background: #19231D !important;
    border: 1px solid #465641 !important;
    border-radius: 10px !important;
    padding: 16px !important;
}

/* Upload dropzone */
[data-testid="stFileUploader"] section {
    background: #202C23 !important;
    border: 1px solid #596B50 !important;
    border-radius: 8px !important;
}

/* Upload button */
[data-testid="stFileUploader"] button {
    background: #344536 !important;
    color: #F0EBDD !important;
    border: 1px solid #596B50 !important;
    border-radius: 6px !important;
}

/* Upload button hover */
[data-testid="stFileUploader"] button:hover {
    background: #465A43 !important;
    color: white !important;
    border-color: #829071 !important;
}

/* Upload text */
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #D5DCCF !important;
}

/* EXPANDERS */
div[data-testid="stExpander"] {
    background: #1D2921;
    border: 1px solid #465641;
    border-radius: 8px;
}

/* TABLES */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #465641;
    border-radius: 8px;
}

/* TABS */
.stTabs [data-baseweb="tab"] {
    color: #C5CCBF;
}

.stTabs [aria-selected="true"] {
    color: #F0B34D !important;
    border-bottom-color: #D89432 !important;
}

/* DIVIDERS */
hr {
    border-color: #465641;
}

/* SCROLLBAR */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #101713;
}

::-webkit-scrollbar-thumb {
    background: #59694D;
    border-radius: 8px;
}

::-webkit-scrollbar-thumb:hover {
    background: #D89432;
}

/* ALERTS */
div[data-testid="stAlert"] {
    border-radius: 7px;
}

footer {
    visibility: hidden;
}

/* ===== PROFESSIONAL TYPOGRAPHY ===== */

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

/* MAIN HEADINGS */
h1, h2, h3 {
    font-family: 'Inter', sans-serif;
    letter-spacing: -0.5px;
    font-weight: 700;
}

/* SIDEBAR NAVIGATION */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111A14, #1C281E);
}

/* Navigation labels */
[data-testid="stSidebar"] label {
    color: #D5DCCF !important;
    font-weight: 500;
    font-size: 14px;
}

/* Selected navigation */
[data-testid="stSidebar"] [role="radio"][aria-checked="true"] {
    color: #F0B34D !important;
    font-weight: 700 !important;
}

/* Selected radio indicator */
[data-testid="stSidebar"] [role="radio"][aria-checked="true"] > div:first-child {
    background-color: #D89432 !important;
    border-color: #F0B34D !important;
}

/* Unselected radio indicator */
[data-testid="stSidebar"] [role="radio"][aria-checked="false"] > div:first-child {
    background-color: transparent !important;
    border-color: #68775E !important;
}

/* Consistent accent color */
:root {
    accent-color: #D89432;
}

/* BUTTON FONT */
.stButton button {
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    letter-spacing: 0.2px;
}

/* SIDEBAR RADIO SPACING */
[data-testid="stSidebar"] [data-testid="stRadio"] {
    padding-top: 8px;
    padding-bottom: 8px;
}

/* SIDEBAR HOVER */
[data-testid="stSidebar"] [role="radio"]:hover {
    background-color: rgba(216, 148, 50, 0.10);
    border-radius: 6px;
}
/* Your existing CSS */

/* RESCUE THEME BUTTONS */

.stButton > button {
    background: linear-gradient(90deg, #657A50, #D89432) !important;
    color: #FFFFFF !important;
    border: 1px solid #E5A343 !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    transition: 0.3s ease !important;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #D89432, #657A50) !important;
    color: #FFFFFF !important;
    border: 1px solid #F1B34D !important;
}

/* ===== AI THERMAL RESCUE - COMPLETE UI STYLE ===== */

/* FONT */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* TEXT */
h1, h2, h3, h4 {
    color: #F3EBDD !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px;
}

p, label, span, li {
    color: #D5DCCF;
}

small, [data-testid="stCaptionContainer"] {
    color: #B8C2B2 !important;
}

/* ALL INPUT FIELDS */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
.stDateInput input,
[data-baseweb="input"] input {
    background-color: #202C23 !important;
    color: #F5F1E8 !important;
    border: 1px solid #596B50 !important;
    border-radius: 7px !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus,
.stNumberInput input:focus,
[data-baseweb="input"] input:focus {
    border: 1px solid #E6A23C !important;
    box-shadow: 0 0 0 1px #E6A23C !important;
}

/* DROPDOWNS */
[data-baseweb="select"] > div {
    background-color: #202C23 !important;
    border-color: #596B50 !important;
    color: #F5F1E8 !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #202C23 !important;
}

[role="option"] {
    color: #F5F1E8 !important;
}

/* RADIO BUTTONS */
[data-testid="stRadio"] label {
    color: #D5DCCF !important;
}

[data-testid="stRadio"] [role="radio"] {
    accent-color: #E6A23C !important;
}

[data-testid="stRadio"] [role="radio"][aria-checked="true"] {
    color: #F0B34D !important;
}

/* CHECKBOXES */
[data-testid="stCheckbox"] label {
    color: #D5DCCF !important;
}

input[type="checkbox"],
input[type="radio"] {
    accent-color: #D89432 !important;
}

/* SLIDERS */
[data-testid="stSlider"] [role="slider"] {
    background-color: #E6A23C !important;
}

/* ALL BUTTONS */
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(110deg, #A9651D, #D89432) !important;
    color: #FFFFFF !important;
    border: 1px solid #E6A23C !important;
    border-radius: 7px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    transition: 0.2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #F0B34D !important;
    color: #151A14 !important;
}

/* SIDEBAR NAVIGATION */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111A14, #1C281E) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #D5DCCF !important;
    font-weight: 500 !important;
}

/* TABS */
.stTabs [data-baseweb="tab"] {
    color: #D5DCCF !important;
    font-weight: 600 !important;
}

.stTabs [aria-selected="true"] {
    color: #F0B34D !important;
    border-bottom-color: #D89432 !important;
}

/* ALERTS */
[data-testid="stAlert"] {
    background: #202C23 !important;
    border: 1px solid #596B50 !important;
    border-radius: 8px !important;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: #1C2920 !important;
    border: 1px dashed #D89432 !important;
    border-radius: 8px !important;
}

/* TABLES */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #465641 !important;
    border-radius: 8px !important;
}

/* LINKS */
a {
    color: #F0B34D !important;
}

/* FOCUS */
*:focus-visible {
    outline-color: #E6A23C !important;
}

/* ===== UNIFIED RESCUE INTERFACE ===== */

/* GENERAL BOXES AND CONTAINERS */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stExpander"],
[data-testid="stFileUploader"],
[data-testid="stAlert"],
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #19231D !important;
    border: 1px solid #465641 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

/* INNER UPLOAD AREA */
[data-testid="stFileUploader"] section {
    background: #202C23 !important;
    border: 1px solid #596B50 !important;
    border-radius: 8px !important;
}

/* TEXT INPUT BOXES */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
.stDateInput input,
[data-baseweb="select"] > div {
    background: #202C23 !important;
    color: #E8E9DF !important;
    border: 1px solid #596B50 !important;
    border-radius: 7px !important;
    box-shadow: none !important;
}

/* REMOVE BLUE FOCUS EFFECTS */
.stTextInput input:focus,
.stTextArea textarea:focus,
.stNumberInput input:focus,
.stDateInput input:focus {
    border: 1px solid #829071 !important;
    box-shadow: 0 0 0 1px #829071 !important;
}

/* ALL SMALL BUTTONS */
[data-testid="stFileUploader"] button,
.stDownloadButton button {
    background: #344536 !important;
    color: #E8E9DF !important;
    border: 1px solid #596B50 !important;
    border-radius: 7px !important;
}

/* MAIN BUTTONS */
.stButton button {
    background: #465A43 !important;
    color: #F0EBDD !important;
    border: 1px solid #687A5D !important;
    border-radius: 7px !important;
}

/* BUTTON HOVER */
.stButton button:hover,
[data-testid="stFileUploader"] button:hover {
    background: #596B50 !important;
    color: white !important;
    border-color: #829071 !important;
}

/* METRIC CARDS */
.metric-card {
    background: #202C23 !important;
    border: 1px solid #465641 !important;
    border-left: 3px solid #687A5D !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

/* TABS */
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #829071 !important;
}

/* RADIO AND CHECKBOX ACCENTS */
input[type="radio"],
input[type="checkbox"] {
    accent-color: #829071 !important;
}

/* REMOVE BRIGHT BLUE LINKS */
a {
    color: #C2CFB9 !important;
}

/* CONSISTENT TEXT */
h1, h2, h3, h4 {
    color: #E8E9DF !important;
}

p, label, span {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

/* REMOVE BLUE STREAMLIT ALERT STYLING */

[data-testid="stAlert"] {
    background: #202C23 !important;
    border: 1px solid #465641 !important;
    border-left: 3px solid #687A5D !important;
    border-radius: 9px !important;
    box-shadow: none !important;
}

[data-testid="stAlert"] > div {
    background: transparent !important;
    color: #D5DCCF !important;
}

[data-testid="stAlert"] p {
    color: #D5DCCF !important;
}

[data-testid="stAlert"] svg {
    color: #A9B89D !important;
    fill: #A9B89D !important;
}

/* REMOVE BLUE HIGHLIGHTS */
:root {
    --primary-color: #829071;
    --secondary-background-color: #202C23;
    --background-color: #101713;
}

/* REMOVE ORANGE LEFT ACCENTS */
.hero,
.metric-card {
    border-left-color: #596B50 !important;
}

/* End of CSS */


</style>
""", unsafe_allow_html=True)


# ---------------- PUBLIC LANDING PAGE ----------------

if "show_app" not in st.session_state:
    st.session_state.show_app = False

if not st.session_state.show_app:

    # Load rescue background image
    image_path = Path(__file__).parent / "rescue_hero.png"

    with open(image_path, "rb") as image_file:
        hero_image = base64.b64encode(image_file.read()).decode("utf-8")

    # Hero section - HTML rendered separately
    components.html(
        f"""
        <div style="
            background-image:
                linear-gradient(90deg,
                    rgba(5,12,9,0.95) 0%,
                    rgba(5,12,9,0.75) 48%,
                    rgba(5,12,9,0.15) 100%),
                url('data:image/png;base64,{hero_image}');

            background-size: cover;
            background-position: center;
            min-height: 460px;
            padding: 55px 45px;
            border-radius: 10px;
            border: 1px solid #66502D;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-sizing: border-box;
            font-family: Arial, sans-serif;
        ">

            <div style="
                color: #E5A343;
                letter-spacing: 3px;
                font-size: 13px;
                font-weight: bold;
            ">
                SEARCH & RESCUE OPERATIONS SYSTEM
            </div>

            <h1 style="
                font-size: 54px;
                color: white;
                margin-top: 25px;
                line-height: 1.1;
            ">
                AI THERMAL<br>
                <span style="color:#E99A27;">RESCUE</span>
            </h1>

            <h3 style="
                color: #E7E9E3;
                font-size: 20px;
            ">
                DETECT • ANALYZE • SUPPORT RESCUE
            </h3>

            <p style="
                max-width: 560px;
                color: #E0E4DC;
                font-size: 16px;
                line-height: 1.8;
            ">
                An AI-powered thermal imaging platform designed
                to assist search-and-rescue operations by identifying
                people in challenging and partially occluded environments.
            </p>

            <div style="
                color: #F1B34D;
                font-size: 13px;
                letter-spacing: 2px;
                margin-top: 25px;
            ">
                THERMAL INTELLIGENCE |
                HUMAN DETECTION |
                RESCUE SUPPORT
            </div>

        </div>
        """,
        height=500,
        scrolling=False
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Enter application button
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        if st.button(
            "🚁 ENTER RESCUE OPERATIONS",
            use_container_width=True
        ):
            st.session_state.show_app = True
            st.rerun()

   # Operational capabilities
    components.html(
        """
        <div style="
            text-align: center;
            padding: 25px;
            border-top: 1px solid #465641;
            margin-top: 15px;
            font-family: Arial, sans-serif;
        ">
            <h3 style="
                color: #E5A343;
                font-size: 22px;
            ">
                OPERATIONAL CAPABILITIES
            </h3>

            <p style="
                color: #C5CCBF;
                font-size: 15px;
                line-height: 2;
            ">
                HUMAN DETECTION &nbsp; | &nbsp;
                BATCH ANALYSIS &nbsp; | &nbsp;
                THERMAL VISUALIZATION &nbsp; | &nbsp;
                MISSION REPORTS
            </p>
        </div>
        """,
        height=150,
        scrolling=False
    )

    st.stop()


# ---------------- LOAD MODEL ----------------


# ---------------- USER AUTHENTICATION ----------------

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:

    st.title("🔐 AI Thermal Rescue")
    st.subheader("Login or Create Your Account")
    st.write("Please sign in to access the AI Thermal Rescue dashboard.")

    login_tab, signup_tab = st.tabs(["Login", "Create Account"])

    # LOGIN
    
    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Email Address")
            login_password = st.text_input("Password", type="password")
            login_button = st.form_submit_button(
                "Login", use_container_width=True
            )

        if login_button:
            try:
                response = supabase.auth.sign_in_with_password({
                    "email": login_email,
                    "password": login_password
                })

                st.session_state.authenticated = True
                st.session_state.auth_user = response.user

                # Record login activity
                try:
                    supabase.table("access_logs").insert({
                        "user_id": response.user.id,
                        "email": response.user.email,
                        "event": "login"
                    }).execute()

                except Exception as e:
                    st.error(f"Activity logging failed: {e}")

                st.success("Login successful!")
                st.rerun()

            except Exception as e:
                st.error(f"Login failed: {e}")

    # SIGN UP
    with signup_tab:
        with st.form("signup_form"):
            signup_email = st.text_input("Email Address", key="signup_email")
            signup_password = st.text_input(
                "Create Password",
                type="password",
                key="signup_password"
            )
            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            signup_button = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if signup_button:
            if signup_password != confirm_password:
                st.error("Passwords do not match.")

            elif len(signup_password) < 6:
                st.error("Password must contain at least 6 characters.")

            else:
                try:
                    response = supabase.auth.sign_up({
                        "email": signup_email,
                        "password": signup_password
                    })

                    if response.session:
                        st.session_state.authenticated = True
                        st.session_state.auth_user = response.user
                        st.success("Account created successfully!")
                        st.rerun()
                    else:
                        st.success(
                            "Account created! Please check your email "
                            "to confirm your account, then log in."
                        )

                except Exception as e:
                    st.error(f"Sign up failed: {e}")

    st.stop()
    # ---------------- ADMIN DATABASE CONNECTION ----------------

if (
    st.session_state.get("authenticated", False)
    and st.session_state.auth_user.email.lower()
    == st.secrets["ADMIN_EMAIL"].lower()
):
    if "admin_supabase" not in st.session_state:
        st.session_state.admin_supabase = create_client(
            st.secrets["SUPABASE_URL"],
            st.secrets["SUPABASE_SERVICE_ROLE_KEY"]
        )
MODEL_PATH = Path(__file__).parent / "best_improved.pt"


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


model = load_model()


# ---------------- SESSION STORAGE ----------------

if "summary" not in st.session_state:
    st.session_state.summary = []

if "results_images" not in st.session_state:
    st.session_state.results_images = {}

if "processed" not in st.session_state:
    st.session_state.processed = False


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🚨 AI THERMAL")
    st.caption("RESCUE INTELLIGENCE SYSTEM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Batch Detection",
            "Detection Review",
            "Thermal Heatmap",
            "Uncertainty Analysis",
            "Duplicate Detection",
            "Model Performance",
            "Error Analysis",
            "Mission Reports",
            "Settings",
            "Admin Dashboard"
        ]
        )

    st.divider()

    # LOGOUT BUTTON
    if st.button("🚪 Logout", use_container_width=True):

        try:
            supabase.table("access_logs").insert({
                "user_id": st.session_state.auth_user.id,
                "email": st.session_state.auth_user.email,
                "event": "logout"
            }).execute()

        except Exception as e:
            st.warning(f"Logout activity logging failed: {e}")

        supabase.auth.sign_out()

        st.session_state.pop("admin_supabase", None)
        st.session_state.pop("auth_user", None)
        st.session_state["authenticated"] = False

        st.rerun()

    st.divider()

    st.markdown("### SYSTEM STATUS")
    st.success("AI Model Loaded")

    st.caption("YOLO-based thermal human detection")

    st.divider()

    st.caption("AI Thermal Rescue | 2026")


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🚨 AI THERMAL RESCUE</h1>
    <p>Intelligent Thermal Human Detection & Disaster Rescue Support Platform</p>
</div>
""", unsafe_allow_html=True)


# ---------------- METRIC CARD FUNCTION ----------------

def metric_card(title, value):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- OVERVIEW PAGE ----------------

if page == "Overview":

    st.subheader("Command Centre Overview")

    summary = st.session_state.summary

    if summary:

        df = pd.DataFrame(summary)

        total_images = len(df)
        total_persons = pd.to_numeric(
            df["Persons Detected"], errors="coerce"
        ).fillna(0).sum()

        detected_images = sum(
            1 for x in summary
            if isinstance(x["Persons Detected"], (int, float))
            and x["Persons Detected"] > 0
        )

    else:

        total_images = 0
        total_persons = 0
        detected_images = 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("IMAGES PROCESSED", total_images)

    with c2:
        metric_card("PERSON DETECTIONS", int(total_persons))

    with c3:
        metric_card("IMAGES WITH DETECTIONS", detected_images)

    with c4:
        metric_card(
            "IMAGES REQUIRING REVIEW",
            detected_images
        )

    st.divider()

    st.subheader("Rescue Operations")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 📸 Batch Thermal Detection")

        st.write(
            "Upload multiple thermal images and automatically "
            "identify possible human presence."
        )

        if st.button("Open Batch Detection"):

            st.session_state.page_request = "Batch Detection"
            st.rerun()

    with col2:

        st.markdown("### 📊 Detection Analytics")

        st.write(
            "Review image-wise detection results and "
            "download rescue mission reports."
        )

        if st.button("Open Mission Reports"):

            st.session_state.page_request = "Mission Reports"
            st.rerun()

    st.divider()

    st.subheader("Recent Detection Activity")

    if summary:

        st.dataframe(
            pd.DataFrame(summary),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
             label="📥 Download Registered Users",
             data=pd.DataFrame(user_data).to_csv(index=False).encode("utf-8"),
             file_name="registered_users.csv",
             mime="text/csv"
        )

    else:

        st.info(
            "No detection activity yet. "
            "Start by uploading thermal images."
        )

elif page == "Settings":

    st.title("⚙️ Settings")
    st.caption("Customize your AI Thermal Rescue experience")

    st.divider()

    st.subheader("👤 Account Information")

    user = st.session_state.auth_user

    st.write("**Registered Email:**", user.email)

    st.divider()

    st.subheader("🎯 Detection Settings")

    if "confidence_threshold" not in st.session_state:
        st.session_state["confidence_threshold"] = 0.25

    if "confidence_slider" not in st.session_state:
        st.session_state["confidence_slider"] = st.session_state["confidence_threshold"]

    def save_confidence():
        st.session_state["confidence_threshold"] = st.session_state["confidence_slider"]

    st.slider(
        "Detection Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        step=0.05,
        key="confidence_slider",
        on_change=save_confidence
    )

    st.info(
        f"Current confidence: {st.session_state['confidence_threshold']:.2f}"
    )

    st.divider()

    st.subheader("🤖 Model Information")

    st.write("**Model:** Improved YOLOv8")
    st.write("**Dataset:** POP Thermal Dataset")
    st.write("**Input Image Size:** 640 × 640")
    st.write("**Detection Class:** Person")

    st.divider()

    st.subheader("ℹ️ About Application")

    st.write("**Application:** AI Thermal Rescue")
    st.write("**Purpose:** AI-powered human detection using thermal images.")
    st.write("**Version:** 1.0")
    st.write("**Year:** 2026")

    st.success("Settings loaded successfully.")
# ---------------- BATCH DETECTION PAGE ----------------
elif page == "Admin Dashboard":

    st.subheader("🔐 Admin Dashboard")

    # Verify administrator
    if st.session_state.auth_user.email.lower() != st.secrets["ADMIN_EMAIL"].lower():

        st.error("Access denied. Admin privileges required.")

    else:

        st.success("Administrator access verified.")

        try:
            admin_db = st.session_state.admin_supabase

            # Registered users
            users_response = admin_db.auth.admin.list_users()

            users = getattr(users_response, "users", users_response)

            user_data = []

            for user in users:
                user_data.append({
                    "Email": user.email,
                    "Registered On": str(user.created_at)
                })

            # Login history
            logs_response = (
                admin_db.table("access_logs")
                .select("email,event,login_time")
                .order("login_time", desc=True)
                .limit(100)
                .execute()
            )

            logs = logs_response.data

            # Dashboard metrics
            col1, col2 = st.columns(2)

            with col1:
                st.metric("TOTAL REGISTERED USERS", len(user_data))

            with col2:
                st.metric("TOTAL LOGIN RECORDS", len(logs))

            st.divider()

            st.subheader("👥 Registered Users")

            if user_data:
                st.dataframe(
                    pd.DataFrame(user_data),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    label="📥 Download Registered Users",
                    data=pd.DataFrame(user_data).to_csv(index=False).encode("utf-8"),
                    file_name="registered_users.csv",
                    mime="text/csv"
                )
            else:
                st.info("No registered users found.")

            st.divider()

            st.subheader("🕒 Recent Login Activity")

            if logs:
                st.dataframe(
                    pd.DataFrame(logs),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    label="📥 Download Login Activity",
                    data=pd.DataFrame(logs).to_csv(index=False).encode("utf-8"),
                    file_name="login_activity.csv",
                    mime="text/csv"
               )
            else:
                st.info("No login activity found.")

        except Exception as e:
            st.error(f"Admin dashboard error: {e}")
elif page == "Batch Detection":

    st.subheader("📸 Batch Thermal Image Detection")

    st.write(
        "Upload multiple thermal images for automated "
        "human detection."
    )

    uploaded_files = st.file_uploader(
        "Select Thermal Images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} images selected successfully."
        )

        if st.button("🚨 Start Batch Detection", type="primary"):
            st.info(
                  f"Detection Confidence Threshold: "
                  f"{st.session_state.get('confidence_threshold', 0.25):.2f}"
            )

            total_images = len(uploaded_files)

            progress = st.progress(0)

            status = st.empty()

            summary = []
            results_images = {}
            image_hashes = {}

            for index, file in enumerate(uploaded_files):

                try:

                    image = Image.open(file).convert("RGB")

                    image_hash = hashlib.sha256(
                    image.tobytes() + str(image.size).encode()
                          ).hexdigest()

                    duplicate_of = image_hashes.get(image_hash)

                    if duplicate_of is None:
                            image_hashes[image_hash] = file.name

                    results = model.predict(
                             source=np.array(image),
                             conf=st.session_state.get("confidence_threshold", 0.25),
                             imgsz=640,
                             verbose=False
                    )

                    result = results[0]

                    person_count = len(result.boxes)

                    confidences = [
                        float(box.conf[0])
                        for box in result.boxes
                    ]

                    avg_confidence = (
                        sum(confidences) / len(confidences)
                        if confidences else 0
                    )

                    if person_count == 0:

                        priority = "No detection"

                    elif person_count <= 2:

                        priority = "Review required"

                    else:

                        priority = "High priority"

                    summary.append({

                        "Image": file.name,

                        "Persons Detected": person_count,

                        "Average Confidence": round(
                            avg_confidence * 100, 2
                        ),

                        "Status": priority

                    })

                    results_images[file.name] = {

                                "original": image,

                                "annotated": result.plot()[:, :, ::-1],

                                "boxes": result.boxes.xyxy.cpu().numpy().tolist(),

                                "confidences": confidences,

                                "count": person_count,

                                "status": priority,

                                "image_hash": image_hash,

                                "duplicate_of": duplicate_of
                                

                      }
                except Exception as e:

                    summary.append({

                        "Image": file.name,

                        "Persons Detected": "Error",

                        "Average Confidence": 0,

                        "Status": "Processing failed"

                    })

                progress.progress(
                    (index + 1) / total_images
                )

                status.write(
                    f"Processing {index + 1} / {total_images}"
                )

            st.session_state.summary = summary

            st.session_state.results_images = results_images

            st.session_state.processed = True

            status.success("✅ Batch processing completed!")

            st.rerun()

    # DISPLAY SAVED RESULTS

    if st.session_state.processed:

        st.divider()

        st.subheader("Detection Summary")

        df = pd.DataFrame(st.session_state.summary)

        valid_counts = pd.to_numeric(
            df["Persons Detected"], errors="coerce"
        )

        total_persons = int(valid_counts.sum())

        detected_images = int(
            (valid_counts > 0).sum()
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("IMAGES PROCESSED", len(df))

        with c2:
            metric_card("PERSON DETECTIONS", total_persons)

        with c3:
            metric_card("IMAGES WITH DETECTIONS", detected_images)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Individual Detection Results")

        for name, data in st.session_state.results_images.items():

            with st.expander(
                f"{name} | {data['count']} person(s)"
            ):

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        data["original"],
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:

                    st.image(
                        data["annotated"],
                        caption="AI Detection",
                        use_container_width=True
                    )

                st.write("Priority:", data["status"])

                for i, confidence in enumerate(
                    data["confidences"]
                ):

                    st.write(
                        f"Person {i+1}: {confidence:.2%}"
                    )


# ---------------- DETECTION REVIEW PAGE ----------------

elif page == "Detection Review":

    st.subheader("🔍 Detection Review Centre")

    if st.session_state.results_images:

        results = st.session_state.results_images

        total = len(results)
        pending = sum(1 for d in results.values() if d["status"] == "Pending")
        reviewed = sum(1 for d in results.values() if d["status"] == "Reviewed")
        attention = sum(1 for d in results.values() if d["status"] == "Needs Attention")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Images", total)
        col2.metric("Reviewed", reviewed)
        col3.metric("Needs Attention", attention)

        filter_status = st.selectbox(
            "Filter by Review Status",
            ["All", "Pending", "Reviewed", "Needs Attention"]
        )

        for name, data in results.items():

            if filter_status != "All" and data["status"] != filter_status:
                continue

            with st.expander(
                f"{name} | {data['count']} detection(s)"
            ):

                st.image(
                    data["annotated"],
                    use_container_width=True
                )

                st.write("Detected People:", data["count"])

                st.write("Detection Confidence:")

                for i, confidence in enumerate(data["confidences"]):
                    st.write(f"Person {i+1}: {confidence:.2%}")

                new_status = st.selectbox(
                    "Update Review Status",
                    ["Pending", "Reviewed", "Needs Attention"],
                    index=(
                        ["Pending", "Reviewed", "Needs Attention"].index(data.get("status", "Pending"))
                        if data.get("status", "Pending") in ["Pending", "Reviewed", "Needs Attention"]
                        else 0
                    ),
                    key=f"review_{name}"
                )

                data["status"] = new_status

    else:

        st.info("No detection records available. Process thermal images first.")
# ---------------- UNCERTAINTY ANALYSIS PAGE ----------------

elif page == "Uncertainty Analysis":

    st.subheader("⚠️ Uncertainty Analysis")

    st.write(
        "Analyse detection confidence scores and identify "
        "predictions that require additional human review."
    )

    if st.session_state.results_images:

        all_confidences = []

        for name, data in st.session_state.results_images.items():

            all_confidences.extend(data.get("confidences", []))

        if all_confidences:

            high = [c for c in all_confidences if c >= 0.70]
            medium = [c for c in all_confidences if 0.40 <= c < 0.70]
            low = [c for c in all_confidences if c < 0.40]

            col1, col2, col3 = st.columns(3)

            col1.metric("High Confidence", len(high))
            col2.metric("Medium Confidence", len(medium))
            col3.metric("Low Confidence", len(low))

            st.divider()

            st.subheader("📊 Confidence Summary")

            average = sum(all_confidences) / len(all_confidences)

            st.metric("Average Detection Confidence", f"{average:.2%}")

            st.progress(average)

            st.divider()

            st.subheader("🔍 Detection-wise Analysis")

            for name, data in st.session_state.results_images.items():

                confidences = data.get("confidences", [])

                if confidences:

                    with st.expander(name):

                        for i, confidence in enumerate(confidences):

                            if confidence >= 0.70:
                                st.success(
                                    f"Person {i+1}: {confidence:.2%} - High Confidence"
                                )

                            elif confidence >= 0.40:
                                st.warning(
                                    f"Person {i+1}: {confidence:.2%} - Medium Confidence"
                                )

                            else:
                                st.error(
                                    f"Person {i+1}: {confidence:.2%} - Low Confidence"
                                )

                        if any(c < 0.40 for c in confidences):
                            st.warning(
                                "Some detections have low confidence. "
                                "Manual review is recommended."
                            )

        else:

            st.info("No detection confidence scores available.")

    else:

        st.info(
            "Please process thermal images in Batch Detection "
            "to view uncertainty analysis."
        )
elif page == "Duplicate Detection":

    st.subheader("🔍 Duplicate Image Detection")

    if st.session_state.results_images:

        results = st.session_state.results_images

        total_images = len(results)

        duplicates = {
            name: data["duplicate_of"]
            for name, data in results.items()
            if data.get("duplicate_of")
        }

        unique_images = total_images - len(duplicates)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Images", total_images)
        col2.metric("Unique Images", unique_images)
        col3.metric("Duplicates Found", len(duplicates))

        st.divider()

        if duplicates:

            st.warning("Duplicate images detected!")

            for name, original in duplicates.items():

                st.write(f"**Duplicate:** {name}")
                st.write(f"**Original Image:** {original}")

        else:

            st.success("No duplicate images found!")

    else:

        st.info("Please process images in Batch Detection first.")
# ---------------- ERROR ANALYSIS PAGE ----------------

elif page == "Error Analysis":

    st.subheader("🚨 Detection Error Analysis")

    st.write(
        "Analyse detection results to identify images "
        "that may require additional manual verification."
    )

    if st.session_state.results_images:

        results = st.session_state.results_images

        total_images = len(results)

        missed = [
            name for name, data in results.items()
            if data.get("count", 0) == 0
        ]

        low_confidence = [
            name for name, data in results.items()
            if any(c < 0.40 for c in data.get("confidences", []))
        ]

        high_confidence = [
            name for name, data in results.items()
            if any(c >= 0.70 for c in data.get("confidences", []))
        ]

        processing_errors = [
            row["Image"] for row in st.session_state.summary
            if row.get("Status") == "Processing failed"
        ]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Images", total_images)
        col2.metric("No Detections", len(missed))
        col3.metric("Low Confidence", len(low_confidence))
        col4.metric("Processing Errors", len(processing_errors))

        st.divider()

        st.subheader("📋 Error Categories")

        if missed:
            st.warning("Images with no person detections")

            for name in missed:
                st.write(f"• {name}")

        if low_confidence:
            st.warning("Images with low-confidence detections")

            for name in low_confidence:
                st.write(f"• {name}")

        if processing_errors:
            st.error("Images that failed during processing")

            for name in processing_errors:
                st.write(f"• {name}")

        if not missed and not low_confidence and not processing_errors:
            st.success("No potential detection issues found.")

        st.divider()

        st.subheader("📊 Detection Analysis")

        detection_data = []

        for name, data in results.items():

            confidences = data.get("confidences", [])

            avg_conf = (
                sum(confidences) / len(confidences) * 100
                if confidences else 0
            )

            detection_data.append({
                "Image": name,
                "Persons Detected": data.get("count", 0),
                "Average Confidence (%)": round(avg_conf, 2),
                "Status": (
                    "No Detection" if data.get("count", 0) == 0
                    else "Low Confidence" if any(c < 0.40 for c in confidences)
                    else "Normal"
                )
            })

        st.dataframe(
            pd.DataFrame(detection_data),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Please process thermal images in Batch Detection first.")
# ---------------- MODEL PERFORMANCE PAGE ----------------#
elif page == "Model Performance":

    st.subheader("📊 Model Performance Analysis")

    st.caption("Evaluation on the labelled POP test dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Precision", "70.01%")
    col2.metric("Recall", "61.53%")
    col3.metric("F1-Score", "65.49%")

    col4, col5 = st.columns(2)

    col4.metric("mAP@0.5", "61.20%")
    col5.metric("mAP@0.5:0.95", "31.49%")

    st.divider()

    st.subheader("Model Information")

    st.write("Model: Improved YOLOv8")
    st.write("Dataset: POP Thermal Dataset")
    st.write("Test Images: 900")
    st.write("Ground Truth Instances: 1,840")
    st.write("Image Size: 640 × 640")

    st.success("Model evaluation completed successfully.")
# ---------------- THERMAL HEATMAP PAGE ----------------

elif page == "Thermal Heatmap":

    st.subheader("🌡️ Thermal Detection Heatmap")

    st.write(
        "Visual representation of AI-detected human regions "
        "in uploaded thermal images."
    )

    if st.session_state.results_images:

        for name, data in st.session_state.results_images.items():

            if data["count"] > 0:

                with st.expander(name):

                    col1, col2 = st.columns(2)

                    with col1:
                        st.image(
                            data["original"],
                            caption="Original Thermal Image",
                            use_container_width=True
                        )

                    with col2:
                        heatmap_image = generate_heatmap(
                        data["original"],
                        data["boxes"]
                        )

                        st.image(
                           heatmap_image,
                           caption="AI Detection Heatmap Overlay",
                           use_container_width=True
                        )

            else:
                st.info(f"No person detected in {name}")

    else:
        st.warning("Please process images in Batch Detection first.")
elif page == "Model Performance":

    st.subheader("📊 Model Performance Analysis")

    st.write(
        "Evaluation metrics should be calculated using "
        "the labelled test dataset."
    )

    st.info(
        "Precision, Recall, F1-score, mAP@0.5 and "
        "mAP@0.5:0.95 will be displayed here after "
        "test-set evaluation."
    )


# ---------------- MISSION REPORT PAGE ----------------

elif page == "Mission Reports":

    st.subheader("📑 Rescue Mission Reports")

    if st.session_state.summary:

        df = pd.DataFrame(st.session_state.summary)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download CSV Report",
            data=csv,
            file_name="AI_Thermal_Rescue_Report.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No reports available. "
            "Complete a batch detection first."
        )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center style='color:#7894AC;'>"
    "AI THERMAL RESCUE | Intelligent Disaster Rescue Support"
    "</center>",
    unsafe_allow_html=True
)
