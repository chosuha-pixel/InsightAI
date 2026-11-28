
import streamlit as st
import joblib

# PAGE CONFIG
st.set_page_config(
    page_title="InsightAI",
    page_icon="🔍",
    layout="wide"
)

# CSS
st.markdown("""
<style>
.stApp {
    background-color: #FFFFFF;
    color: #262626;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #F8F8F8;
}

/* Input */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #262626 !important;
    border: 1px solid #D6D6D6 !important;
    border-radius: 10px !important;
}

/* Tombol biru, tulisan putih */
.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stButton > button p,
.stButton > button span,
.stButton > button div {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
}

/* Dropdown */
div[data-baseweb="select"] {
    background-color: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)


# LOAD MODELS
@st.cache_resource
def load_models():
    fake_model = joblib.load("insightai_fake_model.pkl")
    fake_tfidf = joblib.load("insightai_fake_tfidf.pkl")
    ai_model = joblib.load("insightai_ai_model.pkl")
    ai_tfidf = joblib.load("insightai_ai_tfidf.pkl")

    return fake_model, fake_tfidf, ai_model, ai_tfidf


fake_model, fake_tfidf, ai_model, ai_tfidf = load_models()


# SESSION STATE
defaults = {
    "ai_text": "",
    "hoax_text": "",
    "ai_result": None,
    "hoax_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# SIDEBAR
with st.sidebar:
    menu = st.selectbox(
        "Pilih fitur",
        ["Deteksi AI Text", "Deteksi Hoaks Politik"]
    )


# HEADER
st.title("InsightAI")
st.caption("Deteksi Teks AI dan Berita Politik")
st.divider()


# DETEKSI AI TEXT
if menu == "Deteksi AI Text":

    st.header("Deteksi AI Text")

    text = st.text_area(
        "",
        value=st.session_state.ai_text,
        height=200,
        placeholder="Tempel teks di sini...",
        label_visibility="collapsed"
    )

    st.session_state.ai_text = text
    if not text.strip():
        st.session_state.ai_result = None

    if st.button("Analisis AI", use_container_width=False):

        if text.strip():
            vector = ai_tfidf.transform([text])
            result = ai_model.predict(vector)[0]
            st.session_state.ai_result = result
        else:
            st.session_state.ai_result = None
            st.warning("Masukkan teks terlebih dahulu.")

    if st.session_state.ai_result is not None:

        if st.session_state.ai_result == 1:
            st.success("Teks terdeteksi sebagai AI")
        else:
            st.success("Teks terdeteksi sebagai Human")


# DETEKSI HOAKS POLITIK
else:

    st.header("Deteksi Hoaks Politik")

    text = st.text_area(
        "",
        value=st.session_state.hoax_text,
        height=200,
        placeholder="Tempel berita di sini...",
        label_visibility="collapsed"
    )

    st.session_state.hoax_text = text

    if st.button("Analisis Hoaks", use_container_width=False):

        if text.strip():
            vector = fake_tfidf.transform([text])
            result = fake_model.predict(vector)[0]
            st.session_state.hoax_result = result
        else:
            st.session_state.ai_result = None
            st.warning("Masukkan berita terlebih dahulu.")

    if st.session_state.hoax_result is not None:
        st.info(
            f"Hasil prediksi kelas: {st.session_state.hoax_result}"
        )


# FOOTER
st.divider()
st.caption("InsightAI | Machine Learning Text Classification")
