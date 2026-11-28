
import streamlit as st
import joblib

st.set_page_config(
    page_title="InsightAI",
    page_icon="🔍",
    layout="centered"
)

# CSS
st.markdown("""
<style>
.stApp {
    background-color: #FFFFFF;
    color: #1E293B;
}

[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E2E8F0;
}

h1, h2, h3, p, label {
    color: #1E293B;
}

.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton button:hover {
    background-color: #1D4ED8;
    color: white;
}

.stTextArea textarea {
    background-color: #FFFFFF;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# Load models
@st.cache_resource
def load_models():
    fake_model = joblib.load("insightai_fake_model.pkl")
    fake_tfidf = joblib.load("insightai_fake_tfidf.pkl")
    ai_model = joblib.load("insightai_ai_model.pkl")
    ai_tfidf = joblib.load("insightai_ai_tfidf.pkl")

    return fake_model, fake_tfidf, ai_model, ai_tfidf


fake_model, fake_tfidf, ai_model, ai_tfidf = load_models()


# Session state
for key, value in {
    "ai_text": "",
    "hoax_text": "",
    "ai_result": None,
    "hoax_result": None
}.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Sidebar
with st.sidebar:
    st.title("InsightAI")
    st.caption("Text Classification Platform")
    st.divider()

    menu = st.radio(
        "Pilih Fitur",
        ["Deteksi AI Text", "Deteksi Hoaks Politik"]
    )


# Header
st.title("InsightAI")
st.caption("Platform Deteksi Teks Berbasis Machine Learning")
st.divider()


# AI Detector
if menu == "Deteksi AI Text":

    st.subheader("Deteksi AI Text")
    st.write("Deteksi apakah teks dibuat oleh AI atau manusia.")

    text = st.text_area(
        "Masukkan teks",
        value=st.session_state.ai_text,
        height=200,
        placeholder="Tempel teks di sini..."
    )

    st.session_state.ai_text = text

    if st.button("Analisis", use_container_width=True):
        if text.strip():
            vector = ai_tfidf.transform([text])
            result = ai_model.predict(vector)[0]
            st.session_state.ai_result = result
        else:
            st.warning("Masukkan teks terlebih dahulu.")

    if st.session_state.ai_result is not None:
        st.divider()
        st.subheader("Hasil Analisis")

        if st.session_state.ai_result == 1:
            st.warning("Teks terdeteksi sebagai AI")
        else:
            st.success("Teks terdeteksi sebagai Human")


# Hoax Detector
else:

    st.subheader("Deteksi Hoaks Politik")
    st.write("Klasifikasi teks berita politik berdasarkan dataset.")

    text = st.text_area(
        "Masukkan berita",
        value=st.session_state.hoax_text,
        height=200,
        placeholder="Tempel berita di sini..."
    )

    st.session_state.hoax_text = text

    if st.button("Analisis", use_container_width=True):
        if text.strip():
            vector = fake_tfidf.transform([text])
            result = fake_model.predict(vector)[0]
            st.session_state.hoax_result = result
        else:
            st.warning("Masukkan berita terlebih dahulu.")

    if st.session_state.hoax_result is not None:
        st.divider()
        st.subheader("Hasil Analisis")
        st.info(f"Hasil prediksi kelas: {st.session_state.hoax_result}")


# Footer
st.divider()
st.caption("InsightAI © 2026 | Machine Learning")
