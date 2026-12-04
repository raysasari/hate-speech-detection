
import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from huggingface_hub import hf_hub_download


# ==========================================
# PENGATURAN HALAMAN
# ==========================================

st.set_page_config(
    page_title="Hate Speech Detection",
    page_icon="💬",
    layout="centered"
)


# ==========================================
# DESAIN APLIKASI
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


# ==========================================
# MEMUAT MODEL DAN TOKENIZER
# DARI HUGGING FACE
# ==========================================

# Repository Hugging Face
repo_id = "raysasari/hate-speech-detection"


# Memuat model dan tokenizer
@st.cache_resource
def load_model_and_tokenizer():

    # Mengambil file model dari Hugging Face
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename="fasttext_lstm_model.keras"
    )

    # Mengambil file tokenizer dari Hugging Face
    tokenizer_path = hf_hub_download(
        repo_id=repo_id,
        filename="fasttext_lstm_tokenizer.pkl"
    )

    # Membuka model
    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Membuka tokenizer
    with open(tokenizer_path, 'rb') as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


# Menjalankan proses loading model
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


# Nilai hasil evaluasi model
accuracy = 85.70
precision = 67.15
recall = 76.64
f1_macro = 70.74
f1_weighted = 86.75


# Desain kartu performance
st.markdown("""
<style>

.metric-card {
    border-radius: 18px;
    padding: 22px 12px;
    text-align: center;
    margin-bottom: 14px;
    min-height: 112px;
    border: 2px solid #171717;
    box-shadow: 4px 4px 0px #222222;
}

.metric-pink {
    background-color: #F7DCE8;
}

.metric-blue {
    background-color: #D5EBFC;
}

.metric-purple {
    background-color: #E7DDF8;
}

.metric-name {
    color: #111111;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 8px;
}

.metric-value {
    color: #000000;
    font-size: 32px;
    font-weight: 900;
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


# ==========================================
# JUDUL APLIKASI
# ==========================================

st.title("💬 Hate Speech Detection")

st.write(
    "Aplikasi untuk mengklasifikasikan teks ke dalam tiga kategori."
)

st.info(
    "Masukkan sebuah kalimat atau komentar untuk mengetahui kategorinya."
)


# ==========================================
# INPUT TEKS
# ==========================================

# Menyediakan kolom untuk memasukkan teks
user_text = st.text_area(
    "Masukkan teks di sini:",
    placeholder="Contoh: Type your comment here..."
)


# ==========================================
# PROSES PREDIKSI
# ==========================================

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
        prediction = model.predict(
            padded_text,
            verbose=0
        )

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

        st.write(
            f"Confidence: {confidence:.2f}%"
        )
 
