
import streamlit as st
import joblib

# ==============================
# KONFIGURASI HALAMAN
# ==============================
st.set_page_config(
    page_title="InsightAI",
    page_icon="🔍",
    layout="centered"
)

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_models():
    fake_model = joblib.load("insightai_fake_model.pkl")
    fake_tfidf = joblib.load("insightai_fake_tfidf.pkl")

    ai_model = joblib.load("insightai_ai_model.pkl")
    ai_tfidf = joblib.load("insightai_ai_tfidf.pkl")

    return fake_model, fake_tfidf, ai_model, ai_tfidf


fake_model, fake_tfidf, ai_model, ai_tfidf = load_models()

# ==============================
# SESSION STATE
# ==============================
if "ai_text_saved" not in st.session_state:
    st.session_state.ai_text_saved = ""

if "hoax_text_saved" not in st.session_state:
    st.session_state.hoax_text_saved = ""

if "ai_result" not in st.session_state:
    st.session_state.ai_result = None

if "hoax_result" not in st.session_state:
    st.session_state.hoax_result = None


# ==============================
# CALLBACK INPUT
# ==============================
def save_ai_text():
    st.session_state.ai_text_saved = st.session_state.ai_text_input


def save_hoax_text():
    st.session_state.hoax_text_saved = st.session_state.hoax_text_input


# ==============================
# SIDEBAR
# ==============================
st.sidebar.title("Menu InsightAI")

menu = st.sidebar.selectbox(
    "Pilih fitur",
    ["Deteksi AI Text", "Deteksi Hoaks Politik"]
)

# ==============================
# HEADER
# ==============================
st.title("InsightAI")
st.caption("Deteksi Teks AI dan Berita Politik")

st.divider()

# ==============================
# FITUR 1: DETEKSI AI TEXT
# ==============================
if menu == "Deteksi AI Text":

    st.subheader("Deteksi AI Text")

    st.write(
        "Masukkan teks untuk mengetahui apakah teks "
        "tersebut diprediksi dibuat oleh AI atau manusia."
    )

    # Pulihkan input sebelumnya jika widget belum dibuat
    if "ai_text_input" not in st.session_state:
        st.session_state.ai_text_input = st.session_state.ai_text_saved

    st.text_area(
        "Masukkan teks:",
        key="ai_text_input",
        on_change=save_ai_text,
        height=200,
        placeholder="Ketik atau tempel teks di sini..."
    )

    if st.button("Analisis AI", use_container_width=True):

        text = st.session_state.ai_text_input

        if text.strip():

            vector = ai_tfidf.transform([text])
            result = ai_model.predict(vector)[0]

            st.session_state.ai_result = result
            st.session_state.ai_text_saved = text

        else:
            st.warning("Masukkan teks terlebih dahulu.")

    if st.session_state.ai_result is not None:

        st.divider()
        st.subheader("Hasil Analisis")

        if st.session_state.ai_result == 1:
            st.warning("Teks terdeteksi sebagai AI")
        else:
            st.success("Teks terdeteksi sebagai Human")


# ==============================
# FITUR 2: DETEKSI HOAKS POLITIK
# ==============================
else:

    st.subheader("Deteksi Hoaks Politik")

    st.write(
        "Masukkan berita politik untuk mendapatkan "
        "hasil klasifikasi berdasarkan model."
    )

    if "hoax_text_input" not in st.session_state:
        st.session_state.hoax_text_input = st.session_state.hoax_text_saved

    st.text_area(
        "Masukkan berita:",
        key="hoax_text_input",
        on_change=save_hoax_text,
        height=200,
        placeholder="Ketik atau tempel berita di sini..."
    )

    if st.button("Analisis Hoaks", use_container_width=True):

        text = st.session_state.hoax_text_input

        if text.strip():

            vector = fake_tfidf.transform([text])
            result = fake_model.predict(vector)[0]

            st.session_state.hoax_result = result
            st.session_state.hoax_text_saved = text

        else:
            st.warning("Masukkan berita terlebih dahulu.")

    if st.session_state.hoax_result is not None:

        st.divider()
        st.subheader("Hasil Analisis")

        st.write("Hasil prediksi kelas:", st.session_state.hoax_result)

# ==============================
# FOOTER
# ==============================
st.divider()

st.caption(
    "InsightAI | Sistem Klasifikasi Teks Berbasis Machine Learning"
)
