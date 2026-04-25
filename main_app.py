# main_app.py

import streamlit as st

# ========== Set Page Config ==========
st.set_page_config(page_title="Resume Intelligence Suite", page_icon="🧠", layout="wide")

# ========== Import All Three Modules ==========
from resume_classifier.resume_classifier import run_resume_classifier
from sustainability_checker.sustainability_checker import run_sustainability_checker
from qa_module.qa_module import run_qa_module

st.markdown(
    """
    <style>
        .main {
            background: linear-gradient(180deg, #f8fbff 0%, #ffffff 45%);
        }
        .hero {
            padding: 1rem 1.2rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 40%, #2563eb 100%);
            color: #f8fafc;
            margin-bottom: 1rem;
            box-shadow: 0 8px 28px rgba(37, 99, 235, 0.25);
        }
        .hero h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
        }
        .hero p {
            margin: 0.5rem 0 0 0;
            opacity: 0.95;
        }
        .feature-card {
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            background: #ffffff;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            min-height: 130px;
        }
        .feature-card h3 {
            margin: 0 0 0.3rem 0;
            color: #0f172a;
            font-size: 1.05rem;
        }
        .feature-card p {
            margin: 0;
            color: #475569;
            font-size: 0.92rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🧠 Resume Intelligence Suite</h1>
        <p>One simple workspace for role classification, sustainability scoring, and interview Q&A generation.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ========== Sidebar for Module Selection ==========
module = st.sidebar.radio(
    "Choose a module",
    ("Resume Classifier", "Sustainability Checker", "Q&A Generator")
)

st.sidebar.markdown("---")
st.sidebar.caption("Tip: Upload clear, text-rich resumes for better predictions.")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        """
        <div class="feature-card">
            <h3>📄 Resume Classifier</h3>
            <p>Classifies resumes into likely job domains using NLP-based text features.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="feature-card">
            <h3>🌿 Sustainability Checker</h3>
            <p>Estimates sustainability score and gives quick quality feedback for resumes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        """
        <div class="feature-card">
            <h3>💬 Q&A Generator</h3>
            <p>Fetches role-specific interview questions and answers from your dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(f"### Active Module: **{module}**")

# ========== Render Selected Module ==========
if module == "Resume Classifier":
    run_resume_classifier()

elif module == "Sustainability Checker":
    run_sustainability_checker()

elif module == "Q&A Generator":
    run_qa_module()
