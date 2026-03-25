import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from fpdf import FPDF
from datetime import datetime
from report_db import save_report, get_reports, update_meeting
from database import create_tables
from auth import signup, login
from connection import *
import os

# ---------------- INIT ----------------
create_tables()

if "user" not in st.session_state:
    st.session_state.user = None

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

IMG_SIZE = 224

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg: #0a0e1a;
    --surface: #111827;
    --surface2: #1a2235;
    --accent: #00d4ff;
    --accent2: #7c3aed;
    --accent3: #10b981;
    --danger: #ef4444;
    --warn: #f59e0b;
    --text: #e2e8f0;
    --muted: #64748b;
    --border: rgba(255,255,255,0.07);
    --glow: 0 0 20px rgba(0,212,255,0.15);
}

html, body, .stApp {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* Hide streamlit default elements */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* -------- SIDEBAR -------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1321 0%, #111827 100%) !important;
    border-right: 1px solid var(--border) !important;
    width: 260px !important;
}

section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Syne', sans-serif !important;
    color: var(--accent) !important;
}

/* -------- SIDEBAR LOGO AREA -------- */
.logo-area {
    background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(124,58,237,0.08));
    border-bottom: 1px solid var(--border);
    padding: 24px 20px 20px;
    margin-bottom: 8px;
}

.logo-title {
    font-family: 'Syne', sans-serif;
    font-size: 20px;
    font-weight: 800;
    background: linear-gradient(135deg, #00d4ff, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}

.logo-sub {
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 2px;
}

/* -------- NAV BUTTONS -------- */
.nav-btn {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    border-radius: 10px;
    margin: 3px 0;
    cursor: pointer;
    transition: all 0.2s;
    color: var(--muted);
    font-size: 14px;
    font-weight: 500;
    border: 1px solid transparent;
    text-decoration: none;
    background: transparent;
    width: 100%;
}

.nav-btn:hover, .nav-btn.active {
    background: rgba(0,212,255,0.08);
    color: var(--accent);
    border-color: rgba(0,212,255,0.2);
}

/* -------- PAGE HEADER -------- */
.page-header {
    background: linear-gradient(135deg, var(--surface) 0%, var(--surface2) 100%);
    border-bottom: 1px solid var(--border);
    padding: 24px 36px;
    position: relative;
    overflow: hidden;
}

.page-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(0,212,255,0.06) 0%, transparent 70%);
    border-radius: 50%;
}

.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 28px;
    font-weight: 800;
    background: linear-gradient(135deg, #fff 30%, #00d4ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.page-subtitle {
    font-size: 13px;
    color: var(--muted);
    margin-top: 4px;
}

/* -------- CARDS -------- */
.sv-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
    transition: all 0.2s;
    position: relative;
    overflow: hidden;
}

.sv-card:hover {
    border-color: rgba(0,212,255,0.2);
    box-shadow: var(--glow);
    transform: translateY(-1px);
}

.sv-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    opacity: 0;
    transition: opacity 0.2s;
}

.sv-card:hover::before { opacity: 1; }

/* -------- STAT CARDS -------- */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-bottom: 24px;
}

.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.stat-number {
    font-family: 'Syne', sans-serif;
    font-size: 32px;
    font-weight: 800;
    background: linear-gradient(135deg, #00d4ff, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.stat-label {
    font-size: 12px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 4px;
}

/* -------- BADGES -------- */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.badge-blue { background: rgba(0,212,255,0.15); color: #00d4ff; border: 1px solid rgba(0,212,255,0.3); }
.badge-green { background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
.badge-purple { background: rgba(124,58,237,0.15); color: #a78bfa; border: 1px solid rgba(124,58,237,0.3); }
.badge-red { background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }
.badge-yellow { background: rgba(245,158,11,0.15); color: #f59e0b; border: 1px solid rgba(245,158,11,0.3); }

/* -------- DOCTOR CARD -------- */
.doctor-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    transition: all 0.2s;
}

.doctor-card:hover {
    border-color: rgba(0,212,255,0.2);
    background: var(--surface2);
}

.doctor-avatar {
    width: 44px; height: 44px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(0,212,255,0.2), rgba(124,58,237,0.2));
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    flex-shrink: 0;
}

.doctor-info { flex: 1; margin-left: 14px; }
.doctor-name { font-weight: 600; font-size: 15px; color: var(--text); }
.doctor-spec { font-size: 12px; color: var(--muted); margin-top: 2px; }

/* -------- CHAT BUBBLES -------- */
.chat-wrap { max-height: 300px; overflow-y: auto; padding: 12px; background: var(--bg); border-radius: 12px; border: 1px solid var(--border); margin-bottom: 12px; }
.msg-patient { text-align: right; margin: 8px 0; }
.msg-doctor { text-align: left; margin: 8px 0; }
.bubble {
    display: inline-block;
    max-width: 75%;
    padding: 10px 14px;
    border-radius: 16px;
    font-size: 13px;
    line-height: 1.5;
}
.bubble-patient { background: linear-gradient(135deg, rgba(0,212,255,0.2), rgba(124,58,237,0.2)); border: 1px solid rgba(0,212,255,0.2); border-radius: 16px 4px 16px 16px; }
.bubble-doctor { background: var(--surface2); border: 1px solid var(--border); border-radius: 4px 16px 16px 16px; }
.msg-time { font-size: 10px; color: var(--muted); margin-top: 3px; }

/* -------- REPORT CARD -------- */
.report-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.report-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
}
.report-name { font-family: 'Syne', sans-serif; font-weight: 700; font-size: 16px; }
.report-meta { font-size: 12px; color: var(--muted); }
.report-tags { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }

/* -------- MEETING CARD -------- */
.meeting-card {
    background: linear-gradient(135deg, rgba(0,212,255,0.05), rgba(124,58,237,0.05));
    border: 1px solid rgba(0,212,255,0.15);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.meeting-time { font-size: 13px; color: var(--accent); font-weight: 600; }

/* -------- AUTH FORMS -------- */
.auth-container {
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--bg);
    position: relative;
    overflow: hidden;
}

.auth-bg-glow {
    position: fixed;
    top: -200px; left: -200px;
    width: 600px; height: 600px;
    background: radial-gradient(circle, rgba(0,212,255,0.04) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}

.auth-bg-glow2 {
    position: fixed;
    bottom: -200px; right: -200px;
    width: 600px; height: 600px;
    background: radial-gradient(circle, rgba(124,58,237,0.04) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}

/* -------- ANALYSIS RESULT -------- */
.result-box {
    background: linear-gradient(135deg, var(--surface), var(--surface2));
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 16px;
    padding: 24px;
    margin: 16px 0;
}

.result-title {
    font-family: 'Syne', sans-serif;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 16px;
    color: var(--accent);
}

.result-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
}

.result-row:last-child { border-bottom: none; }
.result-key { color: var(--muted); font-size: 13px; }
.result-val { font-weight: 600; font-size: 14px; }

/* -------- TABS OVERRIDE -------- */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid var(--border) !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 8px 16px !important;
    border: none !important;
    transition: all 0.2s !important;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(124,58,237,0.15)) !important;
    color: var(--accent) !important;
    border: 1px solid rgba(0,212,255,0.3) !important;
}

.stTabs [data-baseweb="tab-panel"] {
    padding-top: 20px !important;
}

/* -------- INPUTS -------- */
.stTextInput > div > div > input,
.stSelectbox > div > div > div,
.stTextArea > div > div > textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: rgba(0,212,255,0.4) !important;
    box-shadow: 0 0 0 2px rgba(0,212,255,0.1) !important;
}

/* -------- BUTTONS -------- */
.stButton > button {
    background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(124,58,237,0.15)) !important;
    border: 1px solid rgba(0,212,255,0.3) !important;
    color: var(--accent) !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 8px 20px !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,212,255,0.25), rgba(124,58,237,0.25)) !important;
    border-color: var(--accent) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(0,212,255,0.2) !important;
}

.stDownloadButton > button {
    background: linear-gradient(135deg, #00d4ff, #7c3aed) !important;
    border: none !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* -------- ALERTS -------- */
.stSuccess > div {
    background: rgba(16,185,129,0.1) !important;
    border: 1px solid rgba(16,185,129,0.3) !important;
    border-radius: 10px !important;
    color: #10b981 !important;
}

.stError > div {
    background: rgba(239,68,68,0.1) !important;
    border: 1px solid rgba(239,68,68,0.3) !important;
    border-radius: 10px !important;
    color: #ef4444 !important;
}

/* -------- FILE UPLOADER -------- */
.stFileUploader > div {
    background: var(--surface) !important;
    border: 2px dashed rgba(0,212,255,0.2) !important;
    border-radius: 14px !important;
    padding: 24px !important;
}

/* -------- DIVIDER -------- */
.sv-divider {
    height: 1px;
    background: var(--border);
    margin: 20px 0;
}

/* -------- SECTION LABEL -------- */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 12px;
    margin-top: 20px;
}

/* -------- MAIN CONTENT WRAPPER -------- */
.main-content {
    padding: 28px 36px;
}

/* -------- SCROLLBAR -------- */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 2px; }

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_retinal_model():
    return tf.keras.models.load_model("model.keras")

@st.cache_resource
def load_skin_model():
    return tf.keras.models.load_model("skin_model.keras")

# ---------------- PREPROCESS ----------------
def preprocess_image(image):
    img = cv2.imdecode(np.frombuffer(image.read(), np.uint8), 1)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))
    return img

# ---------------- PREDICT RETINAL ----------------
def predict_retinal(img):
    model = load_retinal_model()
    dr, heart, hyper = model.predict(img)
    dr_stage = np.argmax(dr)
    heart_pred = "YES" if heart[0][0] > 0.5 else "NO"
    hyper_pred = "YES" if hyper[0][0] > 0.5 else "NO"
    return dr_stage, heart_pred, hyper_pred

# ---------------- PREDICT SKIN ----------------
def predict_skin(img):
    model = load_skin_model()
    classes = ["Actinic Keratosis", "Basal Cell Carcinoma", "Benign Keratosis",
               "Dermatofibroma", "Melanoma", "Melanocytic Nevi", "Vascular Lesion"]
    pred = model.predict(img)
    class_index = np.argmax(pred)
    confidence = float(np.max(pred)) * 100
    return classes[class_index], confidence

# ---------------- PDF REPORT - RETINAL ----------------
def create_retinal_pdf(patient_name, dr, heart, hyper):
    dr_labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    dr_text = dr_labels[dr]

    pdf = FPDF()
    pdf.add_page()
    pdf.set_fill_color(10, 14, 26)

    pdf.set_font("Arial", "B", 20)
    pdf.set_text_color(0, 212, 255)
    pdf.cell(200, 12, "SMARTVISION AI", ln=True, align='C')

    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(180, 180, 200)
    pdf.cell(200, 7, "RETINAL ANALYSIS MEDICAL REPORT", ln=True, align='C')

    pdf.ln(4)
    pdf.set_draw_color(0, 212, 255)
    pdf.set_line_width(0.5)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    pdf.set_font("Arial", size=11)
    pdf.set_text_color(60, 60, 80)
    pdf.cell(200, 8, f"Patient Name : {patient_name}", ln=True)
    pdf.cell(200, 8, f"Report Date  : {datetime.now().strftime('%d %B %Y, %H:%M')}", ln=True)
    pdf.cell(200, 8, f"Analysis Type: Retinal / Diabetic Screening", ln=True)

    pdf.ln(6)
    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(0, 160, 200)
    pdf.cell(200, 10, "DIAGNOSIS RESULTS", ln=True)

    pdf.set_font("Arial", size=11)
    pdf.set_text_color(40, 40, 60)
    pdf.cell(200, 9, f"  Diabetic Retinopathy : {dr_text}", ln=True)
    pdf.cell(200, 9, f"  Heart Disease Risk   : {heart}", ln=True)
    pdf.cell(200, 9, f"  Hypertension Risk    : {hyper}", ln=True)

    pdf.ln(6)
    pdf.set_font("Arial", "B", 11)
    pdf.set_text_color(200, 80, 80)
    pdf.cell(200, 8, "DISCLAIMER", ln=True)
    pdf.set_font("Arial", size=10)
    pdf.set_text_color(100, 100, 120)
    pdf.multi_cell(0, 7, "This report is AI-generated for screening purposes only. "
                         "It is NOT a substitute for professional medical advice. "
                         "Please consult a qualified ophthalmologist or physician for accurate diagnosis and treatment.")

    filename = f"Retinal_{patient_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(filename)
    return filename

# ---------------- PDF REPORT - SKIN ----------------
def create_skin_pdf(patient_name, diagnosis, confidence):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", "B", 20)
    pdf.set_text_color(0, 212, 255)
    pdf.cell(200, 12, "SMARTVISION AI", ln=True, align='C')

    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(180, 180, 200)
    pdf.cell(200, 7, "SKIN LESION ANALYSIS REPORT", ln=True, align='C')

    pdf.ln(4)
    pdf.set_draw_color(0, 212, 255)
    pdf.set_line_width(0.5)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    pdf.set_font("Arial", size=11)
    pdf.set_text_color(60, 60, 80)
    pdf.cell(200, 8, f"Patient Name  : {patient_name}", ln=True)
    pdf.cell(200, 8, f"Report Date   : {datetime.now().strftime('%d %B %Y, %H:%M')}", ln=True)
    pdf.cell(200, 8, f"Analysis Type : Skin Lesion / Dermatology", ln=True)

    pdf.ln(6)
    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(0, 160, 200)
    pdf.cell(200, 10, "DIAGNOSIS RESULTS", ln=True)

    pdf.set_font("Arial", size=12)
    pdf.set_text_color(40, 40, 60)
    pdf.cell(200, 9, f"  Detected Condition : {diagnosis}", ln=True)
    pdf.cell(200, 9, f"  Confidence         : {confidence:.1f}%", ln=True)

    pdf.ln(6)
    pdf.set_font("Arial", "B", 11)
    pdf.set_text_color(200, 80, 80)
    pdf.cell(200, 8, "DISCLAIMER", ln=True)
    pdf.set_font("Arial", size=10)
    pdf.set_text_color(100, 100, 120)
    pdf.multi_cell(0, 7, "This report is AI-generated for screening purposes only. "
                         "It is NOT a substitute for professional medical advice. "
                         "Please consult a qualified dermatologist for accurate diagnosis and treatment.")

    filename = f"Skin_{patient_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(filename)
    return filename

# ================================================================
# SIDEBAR NAV
# ================================================================
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="logo-area">
            <div class="logo-title">⚕ SmartVision AI</div>
            <div class="logo-sub">Medical Intelligence Platform</div>
        </div>
        """, unsafe_allow_html=True)

        if not st.session_state.logged_in:
            menu = st.radio("", ["Login", "Signup"], label_visibility="collapsed")
        else:
            user = st.session_state.user
            role = user[1]

            st.markdown(f"""
            <div style="padding: 14px 16px; background: rgba(0,212,255,0.05); border-radius: 10px; margin-bottom: 16px; border: 1px solid rgba(0,212,255,0.1);">
                <div style="font-size:13px; color: var(--muted);">Logged in as</div>
                <div style="font-family:'Syne',sans-serif; font-weight:700; font-size:15px; color:var(--text);">{user[2]}</div>
                <div style="margin-top:4px;"><span class="badge badge-{'blue' if role=='patient' else 'purple'}">{role}</span></div>
            </div>
            """, unsafe_allow_html=True)

            if role == "patient":
                options = ["Dashboard", "Upload & Analyse", "Doctors", "Chat", "Meetings", "Report History"]
            else:
                options = ["Dashboard", "Patient Requests", "Patient Reports", "Meetings", "Chat"]

            menu = st.radio("", options, label_visibility="collapsed")

            st.markdown('<div style="position:absolute; bottom:20px; width:220px;">', unsafe_allow_html=True)
            if st.button("Logout", use_container_width=True):
                st.session_state.logged_in = False
                st.session_state.user = None
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    return menu

# ================================================================
# AUTH PAGES
# ================================================================
def render_login():
    st.markdown("""
    <div style="text-align:center; padding: 40px 0 20px;">
        <div style="font-family:'Syne',sans-serif; font-size:36px; font-weight:800; background:linear-gradient(135deg,#00d4ff,#7c3aed); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">SmartVision AI</div>
        <div style="color:var(--muted); font-size:14px; margin-top:6px;">Medical Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.markdown("""
        <div class="sv-card" style="padding:32px;">
            <div style="font-family:'Syne',sans-serif; font-size:20px; font-weight:700; margin-bottom:20px; color:var(--text);">Welcome Back </div>
        </div>
        """, unsafe_allow_html=True)

        with st.container():
            email = st.text_input("Email Address", placeholder="you@example.com")
            password = st.text_input("Password", type="password", placeholder="••••••••")

            if st.button("Login →", use_container_width=True):
                user = login(email, password)
                if user:
                    if user[1] == "doctor" and user[7] == 0:
                        st.error("Doctor account pending verification")
                    else:
                        st.session_state.user = user
                        st.session_state.logged_in = True
                        st.success("Login Successful!")
                        st.rerun()
                else:
                    st.error("Invalid email or password")


def render_signup():
    st.markdown("""
    <div style="text-align:center; padding: 30px 0 16px;">
        <div style="font-family:'Syne',sans-serif; font-size:32px; font-weight:800; background:linear-gradient(135deg,#00d4ff,#7c3aed); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">Create Account</div>
        <div style="color:var(--muted); font-size:13px; margin-top:4px;">Join SmartVision AI Platform</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        role = st.selectbox("Role", ["patient", "doctor"],
                            format_func=lambda x: "Patient" if x == "patient" else "Doctor")

        name = st.text_input("Full Name", placeholder="John Doe")
        email = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password", placeholder="Min. 8 characters")

        spec = ""
        reg_no = ""
        if role == "doctor":
            spec = st.text_input("Specialisation", placeholder="e.g. Dermatology, Ophthalmology")
            reg_no = st.text_input("Medical Registration No.", placeholder="MCI/NMC Number")

        if st.button("Create Account →", use_container_width=True):
            if not name or not email or not password:
                st.error("Please fill all required fields")
            elif role == "doctor" and not reg_no.strip():
                st.error("Registration number required for doctors")
            else:
                result = signup(role, name, email, password, reg_no, "", spec)
                if result:
                    st.success("Account created! Please login.")
                else:
                    st.error("Email already exists")

# ================================================================
# PATIENT PAGES
# ================================================================
def render_patient_dashboard():
    user = st.session_state.user
    reports = get_reports()

    st.markdown(f"""
    <div class="page-header">
        <div class="page-title">Good day, {user[2]} </div>
        <div class="page-subtitle">Here's your health overview</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(reports)}</div>
            <div class="stat-label">Total Reports</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        doctors = get_doctors()
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(doctors)}</div>
            <div class="stat-label">Doctors Available</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        conns = get_connections(user[0], "patient")
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(conns)}</div>
            <div class="stat-label">My Doctors</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="section-label">Quick Actions</div>
    """, unsafe_allow_html=True)
    st.info("Use **Upload & Analyse** in the sidebar to generate a new medical report.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_upload():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Upload & Analyse</div>
        <div class="page-subtitle">AI-powered medical image analysis</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    analysis_type = st.selectbox(
        "Select Analysis Type",
        ["Retinal Analysis (Diabetic Screening)", "Skin Lesion Analysis (Dermatology)"],
        index=0
    )

    st.markdown('<div class="sv-divider"></div>', unsafe_allow_html=True)

    file = st.file_uploader(
        "Upload Medical Image (JPG / PNG)",
        type=["jpg", "jpeg", "png"]
    )

    if file:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(file, caption="Uploaded Image", use_column_width=True)
        with col2:
            patient_name = st.text_input("Patient Name", placeholder="Enter patient full name")

            if st.button("🔍 Analyse Image", use_container_width=True):
                if not patient_name:
                    st.warning("Please enter patient name")
                else:
                    with st.spinner("Analysing image with AI..."):
                        file.seek(0)
                        img = preprocess_image(file)

                        if "Retinal" in analysis_type:
                            dr, heart, hyper = predict_retinal(img)
                            dr_labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
                            dr_colors = ["badge-green", "badge-yellow", "badge-yellow", "badge-red", "badge-red"]

                            st.markdown(f"""
                            <div class="result-box">
                                <div class="result-title">🔬 Retinal Analysis Results</div>
                                <div class="result-row">
                                    <span class="result-key">Diabetic Retinopathy</span>
                                    <span class="badge {dr_colors[dr]}">{dr_labels[dr]}</span>
                                </div>
                                <div class="result-row">
                                    <span class="result-key">Heart Disease Risk</span>
                                    <span class="badge {'badge-red' if heart=='YES' else 'badge-green'}">{heart}</span>
                                </div>
                                <div class="result-row">
                                    <span class="result-key">Hypertension Risk</span>
                                    <span class="badge {'badge-red' if hyper=='YES' else 'badge-green'}">{hyper}</span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            pdf = create_retinal_pdf(patient_name, dr, heart, hyper)
                            save_report(patient_name, f"DR:{dr_labels[dr]}", heart, hyper, pdf)

                            with open(pdf, "rb") as f:
                                st.download_button("Download PDF Report", f, pdf,
                                                   mime="application/pdf", use_container_width=True)

                        else:
                            diagnosis, confidence = predict_skin(img)
                            conf_color = "badge-green" if confidence > 80 else "badge-yellow" if confidence > 60 else "badge-red"

                            st.markdown(f"""
                            <div class="result-box">
                                <div class="result-title">Skin Lesion Analysis Results</div>
                                <div class="result-row">
                                    <span class="result-key">Detected Condition</span>
                                    <span class="result-val">{diagnosis}</span>
                                </div>
                                <div class="result-row">
                                    <span class="result-key">Confidence Score</span>
                                    <span class="badge {conf_color}">{confidence:.1f}%</span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            pdf = create_skin_pdf(patient_name, diagnosis, confidence)
                            save_report(patient_name, f"Skin:{diagnosis}", f"{confidence:.1f}%", "N/A", pdf)

                            with open(pdf, "rb") as f:
                                st.download_button("Download PDF Report", f, pdf,
                                                   mime="application/pdf", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_patient_doctors():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Find Doctors</div>
        <div class="page-subtitle">Connect with specialists on the platform</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    doctors = get_doctors()

    if not doctors:
        st.info("No doctors registered on the platform yet.")
    else:
        st.markdown('<div class="section-label">Available Specialists</div>', unsafe_allow_html=True)

        for d in doctors:
            doc_id = d[0]
            doc_name = d[1]
            doc_reg = d[2]
            doc_spec = d[3] if len(d) > 3 and d[3] else "General Practice"

            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"""
                <div class="doctor-card">
                    <div class="doctor-avatar">👨‍⚕️</div>
                    <div class="doctor-info">
                        <div class="doctor-name">Dr. {doc_name}</div>
                        <div class="doctor-spec">🏥 {doc_spec} &nbsp;·&nbsp; 🪪 {doc_reg}</div>
                    </div>
                    <span class="badge badge-blue">Verified</span>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                if st.button(f"Send Request", key=f"req_{doc_id}"):
                    send_request(user[0], doc_id)
                    st.success(f"Request sent to Dr. {doc_name}")

    st.markdown("</div>", unsafe_allow_html=True)


def render_patient_chat():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Chat with Doctors</div>
        <div class="page-subtitle">Secure messaging with your healthcare providers</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    conns = get_connections(user[0], "patient")

    if not conns:
        st.info("No connected doctors. Send a request from the **Doctors** tab first.")
    else:
        for c in conns:
            doc_id, doc_name = c[0], c[1]
            st.markdown(f"""
            <div class="sv-card">
                <div style="font-family:'Syne',sans-serif; font-weight:700; margin-bottom:14px;">Dr. {doc_name}</div>
            """, unsafe_allow_html=True)

            msgs = get_messages(user[0], doc_id)
            if msgs:
                chat_html = '<div class="chat-wrap">'
                for m in msgs:
                    sender, text, time_str = m[0], m[1], m[2]
                    css_class = "msg-patient" if sender == "patient" else "msg-doctor"
                    bubble_class = "bubble bubble-patient" if sender == "patient" else "bubble bubble-doctor"
                    chat_html += f'<div class="{css_class}"><div class="{bubble_class}">{text}</div><div class="msg-time">{time_str[-8:-3] if time_str else ""}</div></div>'
                chat_html += '</div>'
                st.markdown(chat_html, unsafe_allow_html=True)
            else:
                st.markdown('<div style="color:var(--muted); font-size:13px; margin-bottom:10px;">No messages yet. Say hello!</div>', unsafe_allow_html=True)

            col1, col2 = st.columns([4, 1])
            with col1:
                msg_input = st.text_input("Message", key=f"pmsg_{doc_id}", label_visibility="collapsed",
                                          placeholder=f"Type message to Dr. {doc_name}...")
            with col2:
                if st.button("Send ➤", key=f"psend_{doc_id}"):
                    if msg_input:
                        send_message(user[0], doc_id, "patient", msg_input)
                        st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_patient_meetings():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Scheduled Meetings</div>
        <div class="page-subtitle">Your upcoming consultations with doctors</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    reports = get_reports()
    meetings = [r for r in reports if r[6] and r[6].strip()]

    if not meetings:
        st.info("No meetings scheduled yet. Your doctor will share a meeting link when available.")
    else:
        st.markdown('<div class="section-label">Upcoming Consultations</div>', unsafe_allow_html=True)
        for r in meetings:
            # r: id, patient_name, dr, heart, hyper, report_file, meeting_link, created_at
            link = r[6]
            # parse date/time from meeting link field or created_at
            created = r[7] if len(r) > 7 else ""
            st.markdown(f"""
            <div class="meeting-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-family:'Syne',sans-serif; font-weight:700; font-size:16px;"> {r[1]}</div>
                        <div class="meeting-time">{created[:16] if created else 'Scheduled'}</div>
                    </div>
                    <a href="{link}" target="_blank" style="text-decoration:none;">
                        <div style="background:linear-gradient(135deg,#00d4ff,#7c3aed); color:white; padding:10px 20px; border-radius:10px; font-weight:600; font-size:13px;">Join Meeting →</div>
                    </a>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_patient_history():
    st.markdown("""
    <div class="page-header">
        <div class="page-title">Report History</div>
        <div class="page-subtitle">All your past medical analysis reports</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    reports = get_reports()

    if not reports:
        st.info("No reports found. Upload an image to generate your first report.")
    else:
        st.markdown('<div class="section-label">All Reports</div>', unsafe_allow_html=True)
        for r in reports:
            report_id, name, dr, heart, hyper, file_path = r[0], r[1], r[2], r[3], r[4], r[5]
            created = r[7] if len(r) > 7 else ""

            st.markdown(f"""
            <div class="report-card">
                <div class="report-header">
                    <div>
                        <div class="report-name">{name}</div>
                        <div class="report-meta">{created[:16] if created else 'N/A'}</div>
                    </div>
                </div>
                <div class="report-tags">
                    <span class="badge badge-blue">DR: {dr}</span>
                    <span class="badge {'badge-red' if heart=='YES' else 'badge-green'}">Heart: {heart}</span>
                    <span class="badge {'badge-red' if hyper=='YES' else 'badge-green'}">Hyper: {hyper}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if file_path and os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    st.download_button(f"Download Report #{report_id}", f, file_path,
                                       mime="application/pdf", key=f"hist_{report_id}")

    st.markdown("</div>", unsafe_allow_html=True)

# ================================================================
# DOCTOR PAGES
# ================================================================
def render_doctor_dashboard():
    user = st.session_state.user
    reports = get_reports()
    reqs = get_requests(user[0])
    conns = get_connections(user[0], "doctor")

    st.markdown(f"""
    <div class="page-header">
        <div class="page-title">Dr. {user[2]}'s Dashboard 🩺</div>
        <div class="page-subtitle">Patient management overview</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(reqs)}</div>
            <div class="stat-label">Pending Requests</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(conns)}</div>
            <div class="stat-label">Active Patients</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(reports)}</div>
            <div class="stat-label">Total Reports</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_doctor_requests():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Patient Requests</div>
        <div class="page-subtitle">Manage incoming consultation requests</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    reqs = get_requests(user[0])

    if not reqs:
        st.info("No pending requests at the moment.")
    else:
        st.markdown(f'<div class="section-label">{len(reqs)} Pending Request{"s" if len(reqs)>1 else ""}</div>', unsafe_allow_html=True)
        for r in reqs:
            req_id, patient_name = r[0], r[1]
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"""
                <div class="sv-card" style="margin-bottom:8px;">
                    <div style="display:flex; align-items:center; gap:12px;">
                        <div style="width:40px;height:40px;background:rgba(0,212,255,0.1);border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:18px;">🧑</div>
                        <div>
                            <div style="font-weight:600;">{patient_name}</div>
                            <div style="font-size:12px;color:var(--muted);">Requesting consultation</div>
                        </div>
                        <span class="badge badge-yellow" style="margin-left:auto;">Pending</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                if st.button("Accept", key=f"acc_{req_id}"):
                    accept_request(req_id)
                    st.success(f"Accepted {patient_name}")
                    st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


def render_doctor_reports():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Patient Reports</div>
        <div class="page-subtitle">Review AI-generated medical analysis reports</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    reports = get_reports()

    if not reports:
        st.info("No reports available yet.")
    else:
        st.markdown('<div class="section-label">All Patient Reports</div>', unsafe_allow_html=True)
        for r in reports:
            report_id, name, dr, heart, hyper, file_path = r[0], r[1], r[2], r[3], r[4], r[5]
            created = r[7] if len(r) > 7 else ""

            st.markdown(f"""
            <div class="report-card">
                <div class="report-header">
                    <div>
                        <div class="report-name">👤 {name}</div>
                        <div class="report-meta">Generated: {created[:16] if created else 'N/A'}</div>
                    </div>
                    <span class="badge badge-blue">Report #{report_id}</span>
                </div>
                <div class="report-tags">
                    <span class="badge badge-purple">DR: {dr}</span>
                    <span class="badge {'badge-red' if heart=='YES' else 'badge-green'}">Heart: {heart}</span>
                    <span class="badge {'badge-red' if hyper=='YES' else 'badge-green'}">Hyper: {hyper}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if file_path and os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    st.download_button(f"Download Report", f, file_path,
                                       mime="application/pdf", key=f"drep_{report_id}")

    st.markdown("</div>", unsafe_allow_html=True)


def render_doctor_meetings():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Schedule Meetings</div>
        <div class="page-subtitle">Set up consultation meetings with your patients</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    reports = get_reports()

    if not reports:
        st.info("No patient reports yet.")
    else:
        st.markdown('<div class="section-label">Add/Update Meeting Links</div>', unsafe_allow_html=True)
        for r in reports:
            report_id, name = r[0], r[1]
            existing_link = r[6] if r[6] else ""

            st.markdown(f"""
            <div class="sv-card">
                <div style="font-family:'Syne',sans-serif; font-weight:700; margin-bottom:12px;">👤 {name}</div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns([3, 1])
            with col1:
                link = st.text_input(
                    "Google Meet / Zoom Link",
                    value=existing_link,
                    key=f"mlink_{report_id}",
                    placeholder="https://meet.google.com/xxx-xxxx-xxx"
                )
                meet_dt = st.text_input(
                    "Date & Time",
                    key=f"mdt_{report_id}",
                    placeholder="e.g. 2025-04-10 15:00"
                )
            with col2:
                st.markdown('<div style="margin-top:28px;"></div>', unsafe_allow_html=True)
                if st.button("Save", key=f"savemeet_{report_id}", use_container_width=True):
                    full_link = f"{link} | {meet_dt}" if meet_dt else link
                    update_meeting(report_id, full_link)
                    st.success("Meeting link saved!")
                    st.rerun()

            if existing_link:
                actual_link = existing_link.split(" | ")[0]
                dt_part = existing_link.split(" | ")[1] if " | " in existing_link else ""
                st.markdown(f"""
                <div style="margin-top:8px; padding:10px; background:rgba(0,212,255,0.05); border-radius:8px; border:1px solid rgba(0,212,255,0.1);">
                    <span style="font-size:12px; color:var(--muted);">Current: </span>
                    <a href="{actual_link}" target="_blank" style="color:var(--accent); font-size:13px;"> {actual_link}</a>
                    {f'<span style="font-size:12px; color:var(--muted); margin-left:8px;"> {dt_part}</span>' if dt_part else ''}
                </div>
                """, unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_doctor_chat():
    user = st.session_state.user

    st.markdown("""
    <div class="page-header">
        <div class="page-title">Patient Chat</div>
        <div class="page-subtitle">Communicate securely with your patients</div>
    </div>
    <div class="main-content">
    """, unsafe_allow_html=True)

    conns = get_connections(user[0], "doctor")

    if not conns:
        st.info("No connected patients. Accept requests from **Patient Requests** tab.")
    else:
        for c in conns:
            pat_id, pat_name = c[0], c[1]
            st.markdown(f"""
            <div class="sv-card">
                <div style="font-family:'Syne',sans-serif; font-weight:700; margin-bottom:14px;"> {pat_name}</div>
            """, unsafe_allow_html=True)

            msgs = get_messages(pat_id, user[0])
            if msgs:
                chat_html = '<div class="chat-wrap">'
                for m in msgs:
                    sender, text, time_str = m[0], m[1], m[2]
                    css_class = "msg-doctor" if sender == "doctor" else "msg-patient"
                    bubble_class = "bubble bubble-patient" if sender == "doctor" else "bubble bubble-doctor"
                    chat_html += f'<div class="{css_class}"><div class="{bubble_class}">{text}</div><div class="msg-time">{time_str[-8:-3] if time_str else ""}</div></div>'
                chat_html += '</div>'
                st.markdown(chat_html, unsafe_allow_html=True)
            else:
                st.markdown('<div style="color:var(--muted); font-size:13px; margin-bottom:10px;">No messages yet.</div>', unsafe_allow_html=True)

            col1, col2 = st.columns([4, 1])
            with col1:
                msg_input = st.text_input("Message", key=f"dmsg_{pat_id}", label_visibility="collapsed",
                                          placeholder=f"Message to {pat_name}...")
            with col2:
                if st.button("Send ", key=f"dsend_{pat_id}"):
                    if msg_input:
                        send_message(pat_id, user[0], "doctor", msg_input)
                        st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ================================================================
# MAIN ROUTER
# ================================================================
st.set_page_config(page_title="SmartVision AI", layout="wide", page_icon="⚕")

menu = render_sidebar()

if not st.session_state.logged_in:
    if "Login" in menu:
        render_login()
    else:
        render_signup()
else:
    user = st.session_state.user
    role = user[1]

    if role == "patient":
        if "Dashboard" in menu:
            render_patient_dashboard()
        elif "Upload" in menu:
            render_upload()
        elif "Doctors" in menu:
            render_patient_doctors()
        elif "Chat" in menu:
            render_patient_chat()
        elif "Meetings" in menu:
            render_patient_meetings()
        elif "History" in menu:
            render_patient_history()

    else:  # doctor
        if "Dashboard" in menu:
            render_doctor_dashboard()
        elif "Requests" in menu:
            render_doctor_requests()
        elif "Reports" in menu:
            render_doctor_reports()
        elif "Meetings" in menu:
            render_doctor_meetings()
        elif "Chat" in menu:
            render_doctor_chat()