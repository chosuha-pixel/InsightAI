
import streamlit as st
import joblib

# =====================================
# PAGE CONFIG
# =====================================
st.set_page_config(
    page_title="InsightAI",
    page_icon="🔍",
    layout="centered"
)

# =====================================
# CUSTOM CSS
# =====================================
st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #FFFFFF;
    color: #1E293B;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E2E8F0;
}

/* Text */
h1, h2, h3, p, label {
    color: #1E293B;
}

/* Input text */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

/* Tombol Analisis */
.stButton > button,
.stButton > button p,
.stButton > button span,
.stButton > button div {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

/* Saat tombol disentuh */
.stButton > button:hover,
.stButton > button:hover p,
.stButton > button:hover span {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}


/* Footer */
.footer {
    color: #64748B;
    text-align: center;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# LOAD MODELS
# =====================================
@st.cache_resource
def load_models():

    fake_model = joblib.load("insightai_fake_model.pkl")
    fake_tfidf = joblib.load("insightai_fake_tfidf.pkl")

    ai_model = joblib.load("insightai_ai_model.pkl")
    ai_tfidf = joblib.load("insightai_ai_tfidf.pkl")

    return fake_model, fake_tfidf, ai_model, ai_tfidf


fake_model, fake_tfidf, ai_model, ai_tfidf = load_models()


# =====================================
# SESSION STATE
# =====================================
defaults = {
    "ai_text": "",
    "hoax_text": "",
    "ai_result": None,
    "hoax_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================
# SIDEBAR
# =====================================
with st.sidebar:

    st.title("InsightAI")
    st.caption("Text Classification Platform")

    st.divider()

    menu = st.selectbox(
        "Pilih Fitur",
        [
            "Deteksi AI Text",
            "Deteksi Hoaks Politik"
        ],
        label_visibility="collapsed"
    )
        


# =====================================
# HEADER
# =====================================
st.title("InsightAI")

st.caption(
    "Platform Deteksi Teks Berbasis Machine Learning"
)

st.divider()


# =====================================
# AI TEXT DETECTOR
# =====================================
if menu == "Deteksi AI Text":

    st.subheader("Deteksi AI Text")

    st.write(
        "Deteksi apakah teks dibuat oleh AI atau manusia."
    )

    text = st.text_area(
        "",
        value=st.session_state.ai_text,
        height=200,
        placeholder="Tempel teks di sini...",
        label_visibility="collapsed"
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

            st.success("Teks terdeteksi sebagai AI")

        else:

            st.success("Teks terdeteksi sebagai Human")


# =====================================
# POLITICAL HOAX DETECTOR
# =====================================
else:

    st.subheader("Deteksi Hoaks Politik")

    st.write(
        "Klasifikasi teks berita politik berdasarkan dataset."
    )

    text = st.text_area(
        "",
        value=st.session_state.hoax_text,
        height=200,
        placeholder="Tempel berita di sini...",
        label_visibility="collapsed"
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

        st.info(
            f"Hasil prediksi kelas: {st.session_state.hoax_result}"
        )


# =====================================
# FOOTER
# =====================================
st.divider()

st.markdown(
    '<div class="footer">'
    'InsightAI © 2026 | Machine Learning'
    '</div>',
    unsafe_allow_html=True
)
