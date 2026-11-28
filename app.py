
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

# Menyimpan teks agar tidak hilang saat berpindah fitur
if "ai_text" not in st.session_state:
    st.session_state.ai_text = ""

if "hoax_text" not in st.session_state:
    st.session_state.hoax_text = ""

st.title("InsightAI")
st.caption("Deteksi Teks AI dan Berita Politik")

menu = st.sidebar.selectbox(
    "Pilih fitur",
    ["Deteksi AI Text", "Deteksi Hoaks Politik"]
)

if menu == "Deteksi AI Text":
    st.subheader("Deteksi AI Text")

    st.text_area(
        "Masukkan teks untuk mendeteksi AI:",
        key="ai_text"
    )

    if st.button("Analisis AI"):
        if st.session_state.ai_text.strip():
            vector = ai_tfidf.transform([st.session_state.ai_text])
            result = ai_model.predict(vector)[0]

            if result == 1:
                st.warning("Teks terdeteksi sebagai AI")
            else:
                st.success("Teks terdeteksi sebagai Human")
        else:
            st.warning("Masukkan teks terlebih dahulu.")

else:
    st.subheader("Deteksi Hoaks Politik")

    st.text_area(
        "Masukkan berita untuk dianalisis:",
        key="hoax_text"
    )

    if st.button("Analisis Hoaks"):
        if st.session_state.hoax_text.strip():
            vector = fake_tfidf.transform([st.session_state.hoax_text])
            result = fake_model.predict(vector)[0]

            st.write("Hasil prediksi kelas:", result)
        else:
            st.warning("Masukkan berita terlebih dahulu.")
