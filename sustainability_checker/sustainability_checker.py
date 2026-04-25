import streamlit as st
import pickle
import docx
import PyPDF2
import re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

# === Load NLTK Resources ===
@st.cache_resource
def load_nltk_resources():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    return set(stopwords.words('english')), WordNetLemmatizer()

stop_words, lemmatizer = load_nltk_resources()

# === Load Model Files ===
@st.cache_resource
def load_model_files():
    base_path = os.path.dirname(__file__)
    model_path = os.path.join(base_path, "sustainability_model.pkl")
    tfidf_path = os.path.join(base_path, "tfidf_vectorizer.pkl")
    ohe_path = os.path.join(base_path, "one_hot_encoder.pkl")

    if os.path.exists(model_path) and os.path.exists(tfidf_path) and os.path.exists(ohe_path):
        with open(model_path, "rb") as model_file, open(tfidf_path, "rb") as tfidf_file, open(ohe_path, "rb") as ohe_file:
            return pickle.load(model_file), pickle.load(tfidf_file), pickle.load(ohe_file)

    dataset_path = os.path.join(base_path, "Updated_Resume_Screening1.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Missing trained sustainability model artifacts and fallback dataset.")

    data = pd.read_csv(dataset_path).dropna(subset=["Category", "Resume", "Resume Score"])
    if data.empty:
        raise ValueError("Fallback sustainability dataset is empty after removing null rows.")

    cleaned_resume = data["Resume"].astype(str).map(clean_resume)
    tfidf = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2)
    resume_features = tfidf.fit_transform(cleaned_resume).toarray()

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    category_features = ohe.fit_transform(data[["Category"]].astype(str))

    model_input = np.hstack((category_features, resume_features))
    target = data["Resume Score"].astype(float)

    model = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
    model.fit(model_input, target)
    return model, tfidf, ohe

# === Text Extraction ===
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    return ''.join(page.extract_text() for page in reader.pages if page.extract_text())

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return '\n'.join(p.text for p in doc.paragraphs)

def extract_text_from_txt(file):
    raw = file.read()
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        return raw.decode('latin-1', errors='ignore')

def handle_uploaded_file(file):
    ext = file.name.split('.')[-1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(file)
    elif ext == 'docx':
        return extract_text_from_docx(file)
    elif ext == 'txt':
        return extract_text_from_txt(file)
    else:
        raise ValueError("Unsupported file type.")

# === Resume Cleaning ===
def clean_resume(text):
    text = re.sub(r"http\S+", ' ', text)
    text = re.sub(r"RT|cc", ' ', text)
    text = re.sub(r"#\S+", ' ', text)
    text = re.sub(r"@\S+", ' ', text)
    text = text.lower()
    text = re.sub(r"[%s]" % re.escape(r"""!#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""), ' ', text)
    text = re.sub(r"[^\x00-\x7f]", ' ', text)
    text = re.sub(r"\s+", ' ', text).strip()
    words = text.split()
    text = ' '.join(lemmatizer.lemmatize(w) for w in words if w not in stop_words)
    return text

# === Prediction ===
def predict_sustainability_score(text, category):
    model, tfidf, ohe = load_model_files()
    cleaned = clean_resume(text)
    resume_vec = tfidf.transform([cleaned]).toarray()
    cat_vec = ohe.transform(pd.DataFrame([[category]], columns=['Category'])).toarray()
    final_input = np.hstack((cat_vec, resume_vec))
    return model.predict(final_input)[0]

# === Main UI ===
def run_sustainability_checker():
    _, _, ohe = load_model_files()
    st.subheader("🌿 Resume Sustainability Score Predictor")
    st.caption("Upload resumes and choose a job category to estimate sustainability score.")

    uploaded_files = st.file_uploader("Upload Resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)

    sample_categories = ohe.categories_[0].tolist()
    selected_category = st.selectbox("Select Job Category", sample_categories)

    results = []
    MAX_FILE_SIZE_MB = 5

    if uploaded_files:
        for i, file in enumerate(uploaded_files):
            st.divider()
            st.subheader(f"📄 {file.name}")

            if file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                st.warning(f"⚠️ {file.name} exceeds {MAX_FILE_SIZE_MB}MB and was skipped.")
                continue

            try:
                resume_text = handle_uploaded_file(file)
                st.success("Resume text extracted successfully.")

                if st.checkbox(f"Show Extracted Text - {file.name}", value=False):
                    preview = resume_text[:3000] + ('...' if len(resume_text) > 3000 else '')
                    st.text_area("Extracted Text", preview, height=300)

                score = predict_sustainability_score(resume_text, selected_category)

                if score >= 75:
                    feedback = "✅ Strong Resume!"
                elif score >= 50:
                    feedback = "⚠️ Moderate – can be improved."
                else:
                    feedback = "❌ Needs significant improvement."

                st.markdown(f"### 🌱 Sustainability Score: **{round(score, 2)} / 100**")
                st.markdown(f"**Feedback:** {feedback}")

                results.append({
                    "Filename": file.name,
                    "Selected Category": selected_category,
                    "Sustainability Score": round(score, 2)
                })

            except Exception as e:
                st.error(f"❌ Error processing {file.name}: {e}")

        if results:
            st.divider()
            st.subheader("📊 Summary of Scores")
            df_results = pd.DataFrame(results)
            st.dataframe(df_results)

            csv = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📅 Download Results as CSV",
                data=csv,
                file_name="sustainability_scores.csv",
                mime='text/csv'
            )