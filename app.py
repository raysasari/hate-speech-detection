
import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd
import os
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Mengatur tampilan halaman
st.set_page_config(
    page_title="Hate Speech Detection",
    page_icon="💬",
    layout="centered"
)


# Desain aplikasi Pastel Pink dan Baby Blue
st.markdown("""
<style>

/* Background aplikasi */
.stApp {
    background: linear-gradient(
        135deg,
        #FFF1F5,
        #EAF5FF,
        #FDF7FC
    );
}

/* Mengatur lebar halaman */
.block-container {
    max-width: 1000px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Warna judul */
h1, h2, h3 {
    color: #C47798;
}

/* Warna tulisan */
p, label {
    color: #71849B;
}

/* Kotak input teks */
.stTextArea textarea {
    background-color: #FFFFFF;
    border: 1px solid #D9E9FA;
    border-radius: 14px;
    color: #586D85;
}

/* Tombol prediksi */
.stButton > button {
    background-color: #91C5ED;
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 1rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #78B3E2;
    color: #FFFFFF;
}

/* Kotak informasi */
.stAlert {
    border-radius: 14px;
}

/* Garis pemisah */
hr {
    border-color: #EBDCE8;
}

</style>
""", unsafe_allow_html=True)


# Lokasi file model dan tokenizer
folder_path = '/content/drive/MyDrive/NLP hate speech detection'

model_path = os.path.join(folder_path, 'fasttext_lstm_model.keras')
tokenizer_path = os.path.join(folder_path, 'fasttext_lstm_tokenizer.pkl')

# Memuat model dan tokenizer
@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model(model_path, compile=False)

    with open(tokenizer_path, 'rb') as file:
        tokenizer = pickle.load(file)

    return model, tokenizer

model, tokenizer = load_model_and_tokenizer()



# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.divider()

st.markdown(
    "<h2 style='color:#B85F86;'>📊 Model Performance</h2>",
    unsafe_allow_html=True
)

st.write(
    "Evaluation results of the FastText + LSTM model."
)

# Membaca hasil evaluasi dari Google Drive
evaluation_path = os.path.join(
    folder_path,
    'fasttext_lstm_testing_evaluation.csv'
)

evaluation_df = pd.read_csv(evaluation_path)

# Mengambil nilai setiap metrik
metrics = dict(zip(
    evaluation_df['Metric'],
    evaluation_df['Score']
))

# Mengubah nilai menjadi persentase
accuracy = metrics['Accuracy'] * 100
precision = metrics['Precision Macro'] * 100
recall = metrics['Recall Macro'] * 100
f1_macro = metrics['F1 Macro'] * 100
f1_weighted = metrics['F1 Weighted'] * 100

# Desain kartu dengan warna pastel yang lebih terlihat
st.markdown("""
<style>

.metric-card {
    border-radius: 18px;
    padding: 22px 12px;
    text-align: center;
    margin-bottom: 14px;
    min-height: 112px;
    border: 2px solid #FFFFFF;
    box-shadow: 0 4px 12px rgba(100, 100, 130, 0.10);
}

.metric-pink {
    background-color: #F8DCE8;
}

.metric-blue {
    background-color: #D8ECFC;
}

.metric-purple {
    background-color: #E9DFF8;
}

.metric-name {
    color: #59465B;
    font-size: 15px;
    font-weight: 600;
    margin-bottom: 8px;
}

.metric-value {
    color: #49364D;
    font-size: 29px;
    font-weight: 800;
}

</style>
""", unsafe_allow_html=True)

# Baris pertama: tiga metrik
col1, col2, col3 = st.columns(3)

metric_data = [
    (col1, "Accuracy", accuracy, "metric-pink"),
    (col2, "Precision Macro", precision, "metric-blue"),
    (col3, "Recall Macro", recall, "metric-pink")
]

for col, name, value, color_class in metric_data:
    with col:
        st.markdown(f"""
        <div class="metric-card {color_class}">
            <div class="metric-name">{name}</div>
            <div class="metric-value">{value:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

# Baris kedua: dua metrik
col4, col5 = st.columns(2)

metric_data_2 = [
    (col4, "F1 Macro", f1_macro, "metric-blue"),
    (col5, "F1 Weighted", f1_weighted, "metric-purple")
]

for col, name, value, color_class in metric_data_2:
    with col:
        st.markdown(f"""
        <div class="metric-card {color_class}">
            <div class="metric-name">{name}</div>
            <div class="metric-value">{value:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

st.caption(
    "Evaluation results based on the test dataset."
)


# Judul aplikasi
st.title("💬 Hate Speech Detection")
st.write("Aplikasi untuk mengklasifikasikan teks ke dalam tiga kategori.")

st.info(
    "Masukkan sebuah kalimat atau komentar untuk mengetahui kategorinya."
)

# Menyediakan kolom untuk memasukkan teks
user_text = st.text_area(
    "Masukkan teks di sini:",
    placeholder="Contoh: Type your comment here..."
)

# Tombol untuk melakukan prediksi
if st.button("Detect Text"):

    if user_text.strip() == "":
        st.warning("Silakan masukkan teks terlebih dahulu.")

    else:
        # Mengubah teks menjadi angka
        sequence = tokenizer.texts_to_sequences([user_text])

        # Menyamakan panjang teks menjadi 100
        padded_text = pad_sequences(
            sequence,
            maxlen=100,
            padding='post',
            truncating='post'
        )

        # Melakukan prediksi menggunakan model
        prediction = model.predict(padded_text, verbose=0)

        # Mengambil kategori dengan nilai tertinggi
        predicted_class = np.argmax(prediction[0])

        # Daftar kategori
        labels = {
            0: "Hate Speech",
            1: "Offensive Language",
            2: "Neither"
        }

        # Mengambil tingkat keyakinan model
        confidence = prediction[0][predicted_class] * 100

        # Menampilkan hasil prediksi
        st.subheader("Prediction Result")
        st.success(labels[predicted_class])
        st.write(f"Confidence: {confidence:.2f}%") 


# ==========================================



# ==========================================
# NEW APP DESIGN
# ==========================================

st.markdown("""
<style>

/* Background aplikasi */
.stApp {
    background: linear-gradient(
        135deg,
        #FFF0F5,
        #E5F3FF,
        #FFF7FA
    );
}

/* Lebar halaman */
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Semua tulisan utama */
h1, h2, h3, h4, p, label, span {
    color: #171717;
}

/* Judul utama */
h1 {
    font-size: 38px !important;
    font-weight: 900 !important;
}

/* Judul bagian */
h2, h3 {
    font-weight: 850 !important;
}

/* Tulisan biasa */
p, label {
    font-weight: 600 !important;
}

/* Kotak input */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #111111 !important;
    border: 2px solid #222222 !important;
    border-radius: 14px !important;
    font-weight: 600 !important;
}

/* Tombol */
.stButton > button {
    background-color: #A8D5F2 !important;
    color: #111111 !important;
    border: 2px solid #222222 !important;
    border-radius: 13px !important;
    font-weight: 800 !important;
    padding: 0.7rem 1rem !important;
}

.stButton > button:hover {
    background-color: #F4BFD2 !important;
    color: #111111 !important;
    border: 2px solid #111111 !important;
}

/* Kartu performance */
.metric-card {
    background-color: #F7DCE8 !important;
    border: 2px solid #171717 !important;
    border-radius: 18px !important;
    padding: 22px 12px !important;
    text-align: center !important;
    margin-bottom: 15px !important;
    box-shadow: 4px 4px 0px #222222 !important;
}

/* Nama metrik */
.metric-name {
    color: #111111 !important;
    font-size: 16px !important;
    font-weight: 800 !important;
}

/* Angka metrik */
.metric-value {
    color: #000000 !important;
    font-size: 32px !important;
    font-weight: 900 !important;
}

/* Warna kartu biru */
.metric-blue {
    background-color: #D5EBFC !important;
}

/* Warna kartu ungu */
.metric-purple {
    background-color: #E7DDF8 !important;
}

/* Kotak informasi */
.info-card {
    background-color: #FFFFFF !important;
    border: 2px solid #171717 !important;
    border-radius: 16px !important;
    padding: 20px !important;
    box-shadow: 4px 4px 0px #222222 !important;
}

/* Pesan informasi */
.stAlert {
    border: 2px solid #222222 !important;
    border-radius: 14px !important;
}

/* Garis pemisah */
hr {
    border-color: #222222 !important;
    border-width: 1px !important;
}

</style>
""", unsafe_allow_html=True)

