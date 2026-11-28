
# Simpan teks secara terpisah
if "ai_text_saved" not in st.session_state:
    st.session_state.ai_text_saved = ""

if "hoax_text_saved" not in st.session_state:
    st.session_state.hoax_text_saved = ""

def save_ai_text():
    st.session_state.ai_text_saved = st.session_state.ai_text_input

def save_hoax_text():
    st.session_state.hoax_text_saved = st.session_state.hoax_text_input

menu = st.sidebar.selectbox(
    "Pilih fitur",
    ["Deteksi AI Text", "Deteksi Hoaks Politik"]
)

if menu == "Deteksi AI Text":

    st.subheader("Deteksi AI Text")

    if "ai_text_input" not in st.session_state:
        st.session_state.ai_text_input = st.session_state.ai_text_saved

    st.text_area(
        "Masukkan teks untuk mendeteksi AI:",
        key="ai_text_input",
        on_change=save_ai_text
    )

    if st.button("Analisis AI"):
        text = st.session_state.ai_text_input

        if text.strip():
            vector = ai_tfidf.transform([text])
            result = ai_model.predict(vector)[0]

            if result == 1:
                st.warning("Teks terdeteksi sebagai AI")
            else:
                st.success("Teks terdeteksi sebagai Human")
        else:
            st.warning("Masukkan teks terlebih dahulu.")

else:

    st.subheader("Deteksi Hoaks Politik")

    if "hoax_text_input" not in st.session_state:
        st.session_state.hoax_text_input = st.session_state.hoax_text_saved

    st.text_area(
        "Masukkan berita untuk dianalisis:",
        key="hoax_text_input",
        on_change=save_hoax_text
    )

    if st.button("Analisis Hoaks"):
        text = st.session_state.hoax_text_input

        if text.strip():
            vector = fake_tfidf.transform([text])
            result = fake_model.predict(vector)[0]

            st.write("Hasil prediksi kelas:", result)
        else:
            st.warning("Masukkan berita terlebih dahulu.")
