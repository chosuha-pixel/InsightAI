
import streamlit as st
import joblib

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="InsightAI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #080F1D;
        color: #E5EFFF;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 15, 29, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #0D1729;
        border-right: 1px solid #1D2D46;
    }

    [data-testid="stSidebar"] h1 {
        color: #60A5FA;
        font-weight: 800;
    }

    [data-testid="stSidebar"] p {
        color: #94A3B8;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #F1F5F9;
        margin-bottom: 5px;
    }

    .blue-text {
        color: #3B82F6;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 15px;
        margin-bottom: 28px;
    }

    .feature-card {
        background: linear-gradient(135deg, #12233D, #101B30);
        border: 1px solid #233B5E;
        border-radius: 16px;
        padding: 23px;
        margin: 12px 0 22px 0;
    }

    .feature-card h3 {
        color: #60A5FA;
        margin: 0 0 8px 0;
    }

    .feature-card p {
        color: #A9BBD2;
        margin: 0;
        font-size: 14px;
    }

    .result-card {
        background: #101F35;
        border: 1px solid #2563EB;
        border-radius: 14px;
        padding: 22px;
        margin-top: 20px;
    }

    .result-title {
        color: #93C5FD;
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .result-value {
        color: #F8FAFC;
        font-size: 25px;
        font-weight: 800;
        margin-top: 8px;
    }

    .stTextArea textarea {
        background: #101C30 !important;
        color: #E2E8F0 !important;
        border: 1px solid #29415F !important;
        border-radius: 12px !important;
    }

    .stTextArea textarea:focus {
        border: 1px solid #3B82F6 !important;
        box-shadow: 0 0 0 1px #3B82F6 !important;
    }

    .stButton button {
        background: linear-gradient(90deg, #2563EB, #3B82F6);
        color: white;
        border: none;
        border-radius: 10px;
        height: 48px;
        font-weight: 700;
        transition: 0.2s;
    }

    .stButton button:hover {
        background: #1D4ED8;
        color: white;
        border: none;
    }

    div[data-baseweb="select"] > div {
        background: #101C30;
        border-color: #29415F;
        color: white;
    }

    hr {
        border-color: #1E304A;
    }

    .footer {
        color: #64748B;
        font-size: 12px;
        text-align: center;
        padding: 25px 0 10px 0;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODELS
# ==========================================
@st.cache_resource
def load_models():

    fake_model = joblib.load("insightai_fake_model.pkl")
    fake_tfidf = joblib.load("insightai_fake_tfidf.pkl")

    ai_model = joblib.load("insightai_ai_model.pkl")
    ai_tfidf = joblib.load("insightai_ai_tfidf.pkl")

    return fake_model, fake_tfidf, ai_model, ai_tfidf


fake_model, fake_tfidf, ai_model, ai_tfidf = load_models()


# ==========================================
# SESSION STATE
# ==========================================
defaults = {
    "ai_text_saved": "",
    "hoax_text_saved": "",
    "ai_result": None,
    "hoax_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# SAVE INPUT CALLBACKS
# ==========================================
def save_ai_text():
    st.session_state.ai_text_saved = st.session_state.ai_text_input


def save_hoax_text():
    st.session_state.hoax_text_saved = st.session_state.hoax_text_input


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:

    st.markdown("# InsightAI")
    st.caption("INTELLIGENT TEXT ANALYSIS")

    st.divider()

    st.markdown("### NAVIGATION")

    menu = st.radio(
        "Pilih fitur",
        [
            "Deteksi AI Text",
            "Deteksi Hoaks Politik"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### ABOUT")
    st.caption(
        "InsightAI merupakan aplikasi klasifikasi teks "
        "berbasis Machine Learning."
    )

    st.markdown("---")
    st.caption("Version 1.0.0")


# ==========================================
# MAIN HEADER
# ==========================================
st.markdown(
    '<div class="main-title">Insight<span class="blue-text">AI</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent Text Detection Platform</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# AI TEXT DETECTOR
# ==========================================
if menu == "Deteksi AI Text":

    st.markdown("""
    <div class="feature-card">
        <h3>AI Text Detector</h3>
        <p>Analisis teks untuk mengidentifikasi apakah teks
        diprediksi dibuat oleh Artificial Intelligence atau manusia.</p>
    </div>
    """, unsafe_allow_html=True)

    if "ai_text_input" not in st.session_state:
        st.session_state.ai_text_input = st.session_state.ai_text_saved

    st.text_area(
        "Teks",
        key="ai_text_input",
        on_change=save_ai_text,
        height=230,
        placeholder="Tulis atau tempel teks di sini..."
    )

    if st.button("ANALYZE TEXT", use_container_width=True):

        text = st.session_state.ai_text_input

        if text.strip():

            vector = ai_tfidf.transform([text])
            result = ai_model.predict(vector)[0]

            st.session_state.ai_result = result
            st.session_state.ai_text_saved = text

        else:
            st.warning("Silakan isi teks terlebih dahulu.")

    if st.session_state.ai_result is not None:

        st.markdown(
            '<div class="result-card">'
            '<div class="result-title">Analysis Result</div>'
            '</div>',
            unsafe_allow_html=True
        )

        if st.session_state.ai_result == 1:
            st.warning("AI GENERATED — Teks terdeteksi sebagai AI")
        else:
            st.success("HUMAN WRITTEN — Teks terdeteksi sebagai Human")

        st.caption(
            "Hasil merupakan prediksi model Machine Learning, "
            "bukan kepastian asal-usul teks."
        )


# ==========================================
# POLITICAL HOAX DETECTOR
# ==========================================
else:

    st.markdown("""
    <div class="feature-card">
        <h3>Political Hoax Detector</h3>
        <p>Analisis dan klasifikasi teks berita politik
        berdasarkan pola yang dipelajari dari dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    if "hoax_text_input" not in st.session_state:
        st.session_state.hoax_text_input = st.session_state.hoax_text_saved

    st.text_area(
        "Teks",
        key="hoax_text_input",
        on_change=save_hoax_text,
        height=230,
        placeholder="Tulis atau tempel teks di sini..."
    )

    if st.button("ANALYZE NEWS", use_container_width=True):

        text = st.session_state.hoax_text_input

        if text.strip():

            vector = fake_tfidf.transform([text])
            result = fake_model.predict(vector)[0]

            st.session_state.hoax_result = result
            st.session_state.hoax_text_saved = text

        else:
            st.warning("Silakan isi teks terlebih dahulu.")

    if st.session_state.hoax_result is not None:

        st.markdown(
            '<div class="result-card">'
            '<div class="result-title">Classification Result</div>'
            '</div>',
            unsafe_allow_html=True
        )

        st.info(
            f"Hasil prediksi kelas: {st.session_state.hoax_result}"
        )

        st.caption(
            "Hasil klasifikasi mengikuti label dataset "
            "yang digunakan untuk melatih model."
        )


# ==========================================
# FOOTER
# ==========================================
st.divider()

st.markdown(
    '<div class="footer">'
    'INSIGHTAI © 2026 | MACHINE LEARNING TEXT CLASSIFICATION'
    '</div>',
    unsafe_allow_html=True
)
