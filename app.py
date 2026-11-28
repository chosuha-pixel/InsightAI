import streamlit as st
import joblib

st.set_page_config(
    page_title="InsightAI",
    page_icon="🔍",
    layout="centered"
)

@st.cache_resource
def load_models():
    fake_model = joblib.load("insightai_fake_model.pkl")
    fake_tfidf = joblib.load("insightai_fake_tfidf.pkl")
    ai_model = joblib.load("insightai_ai_model.pkl")
    ai_tfidf = joblib.load("insightai_ai_tfidf.pkl")
    return fake_model, fake_tfidf, ai_model, ai_tfidf

fake_model, fake_tfidf, ai_model, ai_tfidf = load_models()

st.title("InsightAI")
st.caption("Deteksi Teks AI dan Berita Politik")

menu = st.sidebar.selectbox(
    "Pilih fitur",
    ["Deteksi AI Text", "Deteksi Hoaks Politik"]
)

text = st.text_area("Masukkan teks untuk dianalisis:")

if st.button("Analisis"):
    if not text.strip():
        st.warning("Masukkan teks terlebih dahulu.")
    elif menu == "Deteksi AI Text":
        result = ai_model.predict(ai_tfidf.transform([text]))[0]
        if result == 1:
            st.warning("Teks terdeteksi sebagai AI")
        else:
            st.success("Teks terdeteksi sebagai Human")
    else:
        result = fake_model.predict(fake_tfidf.transform([text]))[0]
        st.write("Hasil prediksi kelas:", result)
      
