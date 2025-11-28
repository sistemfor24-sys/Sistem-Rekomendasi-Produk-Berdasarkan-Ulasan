import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ===============================
# 1. DATA CONTOH PRODUK + ULASAN
# ===============================
# Dalam tugas asli kamu boleh ganti dengan data dari CSV / database
data = [
    {
        "product_id": 1,
        "product_name": "Kopi Arabica Premium 250g",
        "category": "Minuman",
        "price": 65000,
        "rating": 4.8,
        "reviews": [
            "Rasanya enak dan aromanya kuat, cocok untuk begadang dan kerja.",
            "Kopi berkualitas, tidak terlalu asam, pengiriman cepat.",
            "Tekstur halus, tidak bikin sakit perut, recommended banget."
        ]
    },
    {
        "product_id": 2,
        "product_name": "Kopi Robusta Sachet",
        "category": "Minuman",
        "price": 15000,
        "rating": 4.1,
        "reviews": [
            "Harganya murah, rasa lumayan untuk harian.",
            "Agak pahit tapi masih oke, cocok untuk penikmat kopi kuat.",
            "Kemasannya praktis, tinggal seduh saja."
        ]
    },
    {
        "product_id": 3,
        "product_name": "Teh Hijau Organik",
        "category": "Minuman",
        "price": 30000,
        "rating": 4.5,
        "reviews": [
            "Rasanya segar, tidak terlalu pahit.",
            "Cocok untuk diet dan kesehatan, aromanya lembut.",
            "Enak diminum hangat malam hari, bikin rileks."
        ]
    },
    {
        "product_id": 4,
        "product_name": "Snack Kentang Pedas",
        "category": "Makanan Ringan",
        "price": 12000,
        "rating": 4.2,
        "reviews": [
            "Rasanya gurih dan pedas, bikin ketagihan.",
            "Kurang cocok untuk yang tidak suka pedas.",
            "Teksturnya renyah, enak buat teman nonton film."
        ]
    },
    {
        "product_id": 5,
        "product_name": "Snack Keju Panggang",
        "category": "Makanan Ringan",
        "price": 17000,
        "rating": 4.7,
        "reviews": [
            "Keju-nya kerasa banget, gurih dan enak.",
            "Anak-anak suka, rasanya tidak terlalu asin.",
            "Cocok untuk camilan di kantor."
        ]
    },
    {
        "product_id": 6,
        "product_name": "Headset Wireless Bass Boost",
        "category": "Elektronik",
        "price": 250000,
        "rating": 4.6,
        "reviews": [
            "Suaranya jernih, bass nendang, cocok untuk musik.",
            "Baterai awet, bisa dipakai seharian.",
            "Nyaman di telinga, koneksi Bluetooth stabil."
        ]
    },
    {
        "product_id": 7,
        "product_name": "Earphone Kabel Simple",
        "category": "Elektronik",
        "price": 50000,
        "rating": 4.0,
        "reviews": [
            "Suaranya standar tapi cukup untuk belajar online.",
            "Kabel cukup kuat, tidak mudah putus.",
            "Untuk harga segini sudah sangat oke."
        ]
    }
]

# Ubah ke DataFrame
rows = []
for item in data:
    rows.append({
        "product_id": item["product_id"],
        "product_name": item["product_name"],
        "category": item["category"],
        "price": item["price"],
        "rating": item["rating"],
        # Gabungkan semua ulasan per produk jadi satu teks panjang
        "all_reviews": " ".join(item["reviews"])
    })

df_products = pd.DataFrame(rows)

# ======================================
# 2. MODEL NLP: TF-IDF + COSINE SIMILARITY
# ======================================

# TF-IDF untuk mengubah teks ulasan menjadi vektor numerik
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df_products["all_reviews"])

def recommend_products(user_text, category=None, min_rating=0.0, top_k=5):
    """Mengembalikan daftar rekomendasi produk berdasarkan kemiripan ulasan."""
    # Ubah input user ke vektor
    user_vec = tfidf.transform([user_text])

    # Hitung cosine similarity antara input user dan semua produk
    similarities = cosine_similarity(user_vec, tfidf_matrix).flatten()

    # Tambahkan similarity ke DataFrame
    df_temp = df_products.copy()
    df_temp["similarity"] = similarities

    # Filter berdasarkan kategori dan rating minimum
    if category and category != "Semua":
        df_temp = df_temp[df_temp["category"] == category]
    df_temp = df_temp[df_temp["rating"] >= min_rating]

    # Urutkan dari similarity tertinggi
    df_temp = df_temp.sort_values("similarity", ascending=False)

    # Ambil top_k
    return df_temp.head(top_k)

# ======================
# 3. DESAIN APLIKASI GUI
# ======================

st.set_page_config(
    page_title="Sistem Rekomendasi Produk",
    page_icon="🧠",
    layout="wide"
)

# Judul
st.title("🧠 Sistem Rekomendasi Produk Berdasarkan Ulasan")
st.write(
    """
    Aplikasi ini merupakan contoh **tugas proyek akhir Pemrograman Visual II**  
    dengan **Python + Streamlit** yang memanfaatkan **teknik NLP (TF-IDF) dan cosine similarity**  
    untuk memberikan rekomendasi produk berdasarkan **ulasan / preferensi pengguna**.
    """
)

# ======================
# SIDEBAR - PENGATURAN
# ======================
st.sidebar.header("Pengaturan Rekomendasi")

kategori_opsi = ["Semua"] + sorted(df_products["category"].unique().tolist())
selected_category = st.sidebar.selectbox("Filter Kategori Produk", kategori_opsi)

min_rating = st.sidebar.slider(
    "Minimal Rating Produk",
    min_value=0.0,
    max_value=5.0,
    value=4.0,
    step=0.1
)

top_k = st.sidebar.slider(
    "Jumlah Rekomendasi yang Ditampilkan",
    min_value=1,
    max_value=7,
    value=3
)

st.sidebar.markdown("---")
st.sidebar.caption("Dibuat dengan ❤️ menggunakan Python & Streamlit")

# ======================
# INPUT ULASAN PENGGUNA
# ======================
st.subheader("1. Masukkan Ulasan / Preferensi Anda")

example_text = (
    "Saya suka kopi dengan rasa tidak terlalu pahit, aromanya kuat, "
    "dan enak diminum saat kerja malam."
)

user_review = st.text_area(
    "Tulis ulasan, preferensi, atau deskripsi produk yang Anda inginkan:",
    value=example_text,
    height=120
)

btn_recommend = st.button("🔍 Cari Rekomendasi Produk")

# ======================
# TAMPILKAN DATASET (OPSIONAL)
# ======================
with st.expander("Lihat Data Produk & Ringkasan Ulasan yang Digunakan Model"):
    st.dataframe(
        df_products[["product_name", "category", "price", "rating", "all_reviews"]],
        use_container_width=True
    )

# ======================
# HASIL REKOMENDASI
# ======================
st.subheader("2. Hasil Rekomendasi")

if btn_recommend:
    if not user_review.strip():
        st.warning("Silakan isi ulasan atau preferensi terlebih dahulu.")
    else:
        result = recommend_products(
            user_review,
            category=selected_category,
            min_rating=min_rating,
            top_k=top_k
        )

        if result.empty:
            st.error("Tidak ada produk yang memenuhi kriteria filter (kategori/rating).")
        else:
            # Tampilkan dalam bentuk tabel
            st.write("Berikut rekomendasi produk yang paling mirip dengan ulasan Anda:")

            # Tabel ringkas
            st.dataframe(
                result[["product_name", "category", "price", "rating", "similarity"]],
                use_container_width=True
            )

            # Visualisasi similarity
            st.markdown("### Visualisasi Kemiripan (Cosine Similarity)")
            chart_data = result.set_index("product_name")["similarity"]
            st.bar_chart(chart_data)

            # Detail tiap produk
            st.markdown("### Detail Produk")
            for _, row in result.iterrows():
                with st.container(border=True):
                    st.markdown(f"**{row['product_name']}**")
                    st.markdown(
                        f"Kategori: `{row['category']}` | "
                        f"Harga: Rp {row['price']:,} | "
                        f"Rating: ⭐ {row['rating']} | "
                        f"Similarity: `{row['similarity']:.3f}`"
                    )
                    # Tampilkan ulasan per produk dari data asli
                    original_item = next(
                        item for item in data if item["product_id"] == row["product_id"]
                    )
                    st.markdown("Ulasan Pengguna:")
                    for r in original_item["reviews"]:
                        st.markdown(f"- {r}")

else:
    st.info("Masukkan ulasan Anda lalu klik tombol **Cari Rekomendasi Produk** untuk melihat hasil.")

# ======================
# PENJELASAN TEKNIS APLIKASI
# ======================
with st.expander("Penjelasan Teknis (untuk laporan tugas akhir)"):
    st.markdown(
        """
        **Konsep Sistem Rekomendasi**

        - Aplikasi ini menggunakan pendekatan **content-based filtering**.
        - Setiap produk memiliki kumpulan **teks ulasan** dari pengguna.
        - Ulasan-ulasan tersebut diubah menjadi vektor numerik menggunakan **TF-IDF (Term Frequency–Inverse Document Frequency)**.
        - Ketika pengguna menulis ulasan atau preferensi, teks tersebut juga diubah menjadi vektor TF-IDF.
        - Kemudian dihitung **cosine similarity** antara vektor input pengguna dan vektor tiap produk.
        - Produk dengan nilai similarity tertinggi ditampilkan sebagai rekomendasi.

        **Fitur Visual & Interaktif**

        - Antarmuka GUI dibuat dengan **Streamlit**.
        - Pengguna dapat:
            - Mengisi ulasan sendiri.
            - Mengatur filter **kategori produk**.
            - Mengatur **minimal rating**.
            - Mengatur jumlah rekomendasi yang ingin ditampilkan.
        - Hasil rekomendasi ditampilkan:
            - Dalam bentuk **tabel interaktif**.
            - Dalam bentuk **grafik batang** similarity.
            - Disertai **detail produk + daftar ulasan**.

        Aplikasi ini sudah memenuhi kriteria:
        - Berbasis **Python**.
        - Bersifat **interaktif & visual**.
        - Menggunakan **teknologi AI/ML sederhana (NLP + TF-IDF + cosine similarity)**.
        - Memiliki **GUI** menggunakan Streamlit.
        """
    )
