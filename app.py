if menu == "Deteksi AI Text":
    st.subheader("Deteksi AI Text")

    st.text_area(
        "Teks:",
        key="ai_text_input",
        on_change=save_ai_text,
        height=200
    )

    # Bagian Analisis AI tetap seperti sebelumnya

else:
    st.subheader("Deteksi Hoaks Politik")

    st.text_area(
        "Teks:",
        key="hoax_text_input",
        on_change=save_hoax_text,
        height=200
    )

    # Bagian Analisis Hoaks tetap seperti sebelumnya
